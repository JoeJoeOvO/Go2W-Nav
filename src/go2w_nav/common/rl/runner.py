"""Independent MLP PPO training, single GPU or one process per GPU."""

from __future__ import annotations
import copy
import json
import os
import warnings
from pathlib import Path
from datetime import timedelta
import torch
from torch.utils.tensorboard import SummaryWriter
from .modules import ActorCritic
from .algorithms import PPO
from .skill_metrics import SkillMetrics
from .storage import RolloutStorage
from .utils import assert_finite_tree

_CLIMB_TASKS = {"Go2W-Nav-Climb-Pretrain-v0", "Go2W-Nav-Climb-v0"}


def _sample_count(checkpoint, state):
    """Return the stage's sample count and whether it covers the full history."""
    if "total_samples" in state:
        return int(state["total_samples"]), state.get("total_samples_complete", True)
    # Legacy run.json describes only the last invocation. Its scale cannot be
    # extrapolated across earlier resumes, even if the GPU count is unchanged.
    try:
        run = json.loads(Path(checkpoint).with_name("run.json").read_text())
        if (
            run["task"] == state["task"]
            and run["checkpoint"] is None
            and run["world_size"] == state["world_size"]
            and run["total_environments"] == run["world_size"] * run["environments_per_gpu"]
        ):
            steps = int(state["cfg"]["num_steps_per_env"])
            envs = int(run["total_environments"])
            if steps > 0 and envs > 0:
                return int(state["updates"]) * steps * envs, True
    except (OSError, KeyError, TypeError, ValueError):
        pass
    return 0, False


class SkillRunner:
    def __init__(self, env, cfg, output, task):
        self.env, self.task = env, task
        self.cfg = copy.deepcopy(cfg)
        self.device = env.device
        self.rank = int(os.environ.get("RANK", 0))
        self.world = int(os.environ.get("WORLD_SIZE", 1))
        self.output = Path(output)
        if self.world > 1:
            if not torch.distributed.is_initialized():
                torch.distributed.init_process_group("nccl", timeout=timedelta(minutes=15))
            multi = {"global_rank": self.rank, "world_size": self.world}
        else:
            multi = None
        obs = env.get_observations().to(self.device)
        policy_cfg = copy.deepcopy(cfg["policy"])
        if policy_cfg.pop("class_name") != "ActorCritic":
            raise ValueError("Only the MLP skill policies are supported")
        policy = ActorCritic(obs, cfg["obs_groups"], env.num_actions, **policy_cfg).to(self.device)
        storage = RolloutStorage("rl", env.num_envs, cfg["num_steps_per_env"], obs, [env.num_actions], self.device)
        alg_cfg = copy.deepcopy(cfg["algorithm"])
        if alg_cfg.pop("class_name") != "PPO":
            raise ValueError("Only PPO is supported for skill reproduction")
        self.alg = PPO(policy, storage, device=self.device, multi_gpu_cfg=multi, **alg_cfg)
        self.updates = 0
        self.total_samples = 0
        self.total_samples_complete = True
        self.output.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(str(self.output / "tensorboard")) if self.rank == 0 else None
        self.episode_reward = torch.zeros(env.num_envs, device=self.device)
        self.episode_length = torch.zeros_like(self.episode_reward)

    def load(self, checkpoint, pretrain=False):
        state = torch.load(checkpoint, map_location=self.device, weights_only=False)
        expected = "Go2W-Nav-Climb-Pretrain-v0" if pretrain else self.task
        if state.get("task") != expected:
            raise ValueError(f'Expected checkpoint task {expected}; got {state.get("task")}')
        self.alg.policy.load_state_dict(state["model_state_dict"], strict=True)
        self.alg.optimizer.load_state_dict(state["optimizer_state_dict"])
        # PPO adjusts its own rate before the first optimizer step. Only a Rough
        # transfer starts that schedule from the new stage's configured rate.
        if not pretrain:
            self.alg.learning_rate = self.alg.optimizer.param_groups[0]["lr"]
        # Counts in this project are completed updates, not the original zero-based labels.
        self.updates = 0 if pretrain else int(state["updates"])
        self.total_samples, self.total_samples_complete = (0, True) if pretrain else _sample_count(checkpoint, state)
        if not self.total_samples_complete and self.rank == 0:
            warnings.warn(
                "Incomplete sample history: total_samples excludes training before the first "
                "resume without a recoverable sample count.",
                stacklevel=2,
            )
        if not pretrain and self.task == "Go2W-Nav-Jump-v0":
            from go2w_nav.terrain_free_loco.skills.jump.mdp.curriculum import restore_jump_curriculum

            restore_jump_curriculum(self.env, state, self.rank, self.world)
        elif not pretrain and self.task in _CLIMB_TASKS:
            from go2w_nav.terrain_free_loco.skills.climb.mdp.checkpoint import restore_climb_curriculum

            restore_climb_curriculum(self.env, state, self.rank, self.world)

    def save(self):
        extra = {}
        if self.task == "Go2W-Nav-Jump-v0":
            from go2w_nav.terrain_free_loco.skills.jump.mdp.curriculum import jump_curriculum_state

            # Every rank participates before rank zero writes the shared checkpoint.
            extra["jump_curriculum"] = jump_curriculum_state(self.env, self.world)
        elif self.task in _CLIMB_TASKS:
            from go2w_nav.terrain_free_loco.skills.climb.mdp.checkpoint import climb_curriculum_state

            extra["climb_curriculum"] = climb_curriculum_state(self.env, self.world)
        if self.rank == 0:
            torch.save(
                {
                    "task": self.task,
                    "updates": self.updates,
                    "total_samples": self.total_samples,
                    "total_samples_complete": self.total_samples_complete,
                    "world_size": self.world,
                    "model_state_dict": self.alg.policy.state_dict(),
                    "optimizer_state_dict": self.alg.optimizer.state_dict(),
                    "cfg": self.cfg,
                    **extra,
                },
                self.output / f"model_{self.updates:06d}.pt",
            )

    def learn(self, updates):
        self.alg.policy.train()
        if self.world > 1:
            self.alg.broadcast_parameters()
        # Preserve the original runner's randomized initial episode lengths.
        self.env.episode_length_buf = torch.randint_like(
            self.env.episode_length_buf, high=int(self.env.max_episode_length)
        )
        obs = self.env.get_observations().to(self.device)
        for _ in range(updates):
            totals = torch.zeros(5, device=self.device)
            metrics = SkillMetrics(self.env.num_envs)
            with torch.inference_mode():
                for _ in range(self.cfg["num_steps_per_env"]):
                    actions = self.alg.act(obs)
                    obs, rewards, dones, extras = self.env.step(actions)
                    obs = obs.to(self.device)
                    assert_finite_tree(obs, "observations")
                    assert_finite_tree(rewards, "rewards")
                    self.alg.process_env_step(obs, rewards, dones, extras)
                    self.episode_reward += rewards
                    self.episode_length += 1
                    ended = dones.bool()
                    finished_rewards = self.episode_reward[ended]
                    metrics.add(extras, finished_rewards.numel())
                    totals[0] += rewards.sum()
                    totals[1] += rewards.numel()
                    totals[2] += finished_rewards.sum()
                    totals[3] += self.episode_length[ended].sum()
                    totals[4] += finished_rewards.numel()
                    self.episode_reward[ended] = 0
                    self.episode_length[ended] = 0
                self.alg.compute_returns(obs)
            losses = self.alg.update()
            assert_finite_tree(losses, "losses")
            self.updates += 1
            self.total_samples += self.cfg["num_steps_per_env"] * self.env.num_envs * self.world
            values = torch.tensor(list(losses.values()), device=self.device)
            if self.world > 1:
                torch.distributed.all_reduce(values)
                values /= self.world
                torch.distributed.all_reduce(totals)
            record = dict(zip(losses, values.tolist()))
            record.update(
                update=self.updates,
                reward_per_step=(totals[0] / totals[1]).item(),
                learning_rate=self.alg.learning_rate,
                total_samples=self.total_samples,
                total_samples_complete=self.total_samples_complete,
            )
            if totals[4] > 0:
                record["episode_reward"] = (totals[2] / totals[4]).item()
                record["episode_length"] = (totals[3] / totals[4]).item()
            env_log = metrics.reduce(self.world)
            if self.writer:
                for name, value in record.items():
                    self.writer.add_scalar(name, value, self.updates)
                for name, value in env_log.items():
                    self.writer.add_scalar(name, value, self.updates)
                with (self.output / "metrics.jsonl").open("a") as f:
                    f.write(json.dumps({**record, **env_log}) + "\n")
                # Keep stdout compact: core losses plus task metrics, not every reward term.
                compact = {k: round(v, 4) for k, v in env_log.items() if k.startswith("Metrics/")}
                print(json.dumps({**record, **compact}), flush=True)
            if self.updates % self.cfg["save_interval"] == 0:
                self.save()
        self.save()
        if self.writer:
            self.writer.close()
