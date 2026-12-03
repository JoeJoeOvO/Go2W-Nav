"""PPO with uint8 CPU occupancy storage and explicit terminal-state bootstraps."""
import json
import time
from dataclasses import asdict
import torch
from .network import LatentActorCritic
from . import distributed as multi
from .config import PlannerConfig


def generalized_advantage(rewards, values, next_values, terminated, done, gamma, lam):
    advantage = torch.zeros_like(rewards)
    carry = torch.zeros_like(rewards[0])
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * next_values[t] * (~terminated[t]) - values[t]
        carry = delta + gamma * lam * (~done[t]) * carry
        advantage[t] = carry
    return advantage, advantage + values


def terrain_statistics(episodes):
    result = {}
    for episode in episodes:
        row = result.setdefault(episode['terrain'], dict(episodes=0, successes=0, failures=0, timeouts=0,
            energy_j=0., seconds=0., final_distance=0.))
        row['episodes'] += 1
        for key, source in [('successes', 'success'), ('failures', 'failure'), ('timeouts', 'timeout'),
                            ('energy_j', 'energy_j'), ('seconds', 'seconds'), ('final_distance', 'final_distance')]:
            row[key] += episode[source]
    for row in result.values():
        n = row['episodes']
        row['success_rate'] = row['successes'] / n
        for key in ('energy_j', 'seconds', 'final_distance'):
            row['mean_' + key] = row.pop(key) / n
    return result


class PlannerPPO:
    def __init__(self, env, output, ae_checkpoint, ae_sha256):
        self.env, self.cfg, self.output = env, env.config, output
        self.policy = LatentActorCritic().to(env.device)
        if multi.active():
            for tensor in self.policy.state_dict().values():
                torch.distributed.broadcast(tensor, src=0)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=self.cfg.learning_rate)
        self.ae_checkpoint, self.ae_sha256 = ae_checkpoint, ae_sha256
        self.iteration, self.samples = 0, 0
        self.visual = torch.zeros(self.cfg.num_envs, 128, device=env.device)
        self.versions = torch.full_like(env.scan_version, -1)

    @torch.no_grad()
    def prediction(self, obs):
        changed = self.versions != self.env.scan_version
        if changed.any():
            for ids in changed.nonzero().flatten().split(self.cfg.sensor_batch_size):
                self.visual[ids] = self.policy.visual(obs['occ'][ids])
            self.versions[changed] = self.env.scan_version[changed]
        return self.policy(obs, self.visual)

    @torch.no_grad()
    def collect(self):
        cfg, env = self.cfg, self.env
        # Copies before simulation: occ/last_action buffers are mutated in place.
        rows = {k: [] for k in ('occ', 'proprio', 'goal', 'raw', 'logprob', 'value', 'next_value', 'reward', 'terminated', 'done')}
        episodes = []
        obs_storage = {k: torch.empty((cfg.horizon, *v.shape), dtype=v.dtype, device='cpu')
                       for k, v in env.observe().items()}
        for t in range(cfg.horizon):
            obs = env.observe()
            distribution, value = self.prediction(obs)
            raw = distribution.sample()
            for key in ('occ', 'proprio', 'goal'):
                obs_storage[key][t].copy_(obs[key])
            rows['raw'].append(raw)
            rows['logprob'].append(distribution.log_prob(raw).sum(-1))
            rows['value'].append(value)
            next_obs, reward, terminated, done, info, success = env.step(raw.tanh())
            _, next_value = self.prediction(next_obs)
            rows['next_value'].append(next_value)
            rows['reward'].append(reward)
            rows['terminated'].append(terminated)
            rows['done'].append(done)
            episodes.extend(info)
            env.finish_episodes(done, success)
        data = {k: torch.stack(v) for k, v in rows.items() if v}
        data.update(obs_storage)
        advantage, returns = generalized_advantage(data['reward'], data['value'], data['next_value'],
            data['terminated'], data['done'], cfg.gamma, cfg.gae_lambda)
        moments = multi.summed(torch.stack((advantage.double().sum(), advantage.double().square().sum(),
            advantage.new_tensor(advantage.numel(), dtype=torch.float64))))
        mean = moments[0] / moments[2]
        std = (moments[1] / moments[2] - mean.square()).clamp_min(1e-16).sqrt()
        data['advantage'] = ((advantage - mean) / std).float()
        data['returns'] = returns
        return {k: v.flatten(0, 1) for k, v in data.items()}, episodes

    def update(self, data):
        cfg = self.cfg
        n = len(data['raw'])
        metrics, stop = [], False
        # Equal number of logical minibatches per rank; microbatches bound CNN memory.
        groups = min(cfg.minibatches, cfg.horizon * (cfg.total_envs // cfg.world_size if cfg.total_envs else cfg.num_envs))
        for _ in range(cfg.epochs):
            for indices in torch.randperm(n).tensor_split(groups):
                count = multi.summed(torch.tensor(float(len(indices)), device=self.env.device))
                self.optimizer.zero_grad(set_to_none=True)
                sums = torch.zeros(4, device=self.env.device)
                for idx in indices.split(cfg.batch_size):
                    batch = {k: v[idx.to(v.device)].to(self.env.device) for k, v in data.items()}
                    distribution, value = self.policy(batch)
                    logprob = distribution.log_prob(batch['raw']).sum(-1)
                    logratio = logprob - batch['logprob']
                    ratio = logratio.exp()
                    surrogate = torch.minimum(ratio * batch['advantage'], ratio.clamp(1-cfg.clip, 1+cfg.clip) * batch['advantage'])
                    value_loss = (value - batch['returns']).square().mean()
                    entropy = distribution.entropy().sum(-1).mean()
                    loss = -surrogate.mean() + .5 * value_loss - cfg.entropy_weight * entropy
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Nonfinite PPO loss')
                    (loss * (len(idx) / count)).backward()
                    sums += torch.stack((loss.detach(), value_loss.detach(), entropy.detach(),
                        ((ratio - 1) - logratio).mean().detach())) * len(idx)
                summary = multi.summed(sums) / count
                # Global decision: every rank stops at exactly the same minibatch.
                if cfg.target_kl > 0 and summary[3] > 1.5 * cfg.target_kl:
                    self.optimizer.zero_grad(set_to_none=True)
                    stop = True
                    break
                multi.sync_gradients(self.policy.parameters())
                grad = torch.nn.utils.clip_grad_norm_(self.policy.parameters(), cfg.max_grad_norm)
                if not torch.isfinite(grad):
                    raise FloatingPointError('Nonfinite PPO gradient')
                self.optimizer.step()
                metrics.append([*summary.tolist(), float(grad)])
            if stop:
                break
        self.versions.fill_(-1)
        values = torch.tensor(metrics).mean(0).tolist() if metrics else [0.] * 5
        result = dict(zip(('loss', 'value_loss', 'base_normal_entropy', 'approx_kl', 'grad_norm'), values))
        result.update(optimizer_steps=len(metrics), kl_early_stop=stop, final_kl=float(summary[3]))
        return result

    def save(self, path):
        checkpoint = dict(policy=self.policy.state_dict(), optimizer=self.optimizer.state_dict(),
            iteration=self.iteration, samples=self.samples, config=asdict(self.cfg),
            autoencoder=self.ae_checkpoint, ae_sha256=self.ae_sha256,
            terrain_levels=self.env.level.cpu(), curriculum_episodes=self.env.episodes.cpu(),
            curriculum_wins=self.env.wins.cpu(), torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            action_interface=self.env.interface, format_version=1)
        temporary = path.with_suffix('.tmp')
        torch.save(checkpoint, temporary)
        temporary.replace(path)

    def restore(self, checkpoint):
        if checkpoint['ae_sha256'] != self.ae_sha256:
            raise ValueError('Resume decoder hash mismatch')
        if asdict(PlannerConfig(**checkpoint['config'])) != asdict(self.cfg):
            raise ValueError('Resume config mismatch; use the saved config unchanged')
        self.policy.load_state_dict(checkpoint['policy'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.iteration, self.samples = checkpoint['iteration'], checkpoint['samples']
        for key, field in [('terrain_levels', 'level'), ('curriculum_episodes', 'episodes'), ('curriculum_wins', 'wins')]:
            getattr(self.env, field).copy_(checkpoint[key].to(self.env.device))
        torch.set_rng_state(checkpoint['torch_rng'].cpu())
        if checkpoint['cuda_rng'] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in checkpoint['cuda_rng']])
        self.env.reset(self.env.ids)  # Simulator trajectories are intentionally restarted.
        self.versions.fill_(-1)

    def train(self, iterations, save_interval=50):
        def synchronize():
            if str(self.env.device).startswith('cuda'):
                torch.cuda.synchronize(self.env.device)
            if multi.active():
                torch.distributed.barrier()

        for _ in range(iterations):
            synchronize()
            if str(self.env.device).startswith('cuda'):
                torch.cuda.reset_peak_memory_stats(self.env.device)
            start = time.monotonic()
            data, episodes = self.collect()
            synchronize()
            collection_end = time.monotonic()
            metrics = self.update(data)
            synchronize()
            update_end = time.monotonic()
            metrics.update(collection_seconds=collection_end-start,
                           ppo_seconds=update_end-collection_end,
                           peak_torch_allocated_gib=torch.cuda.max_memory_allocated(self.env.device)/2**30
                               if str(self.env.device).startswith('cuda') else 0.,
                           peak_torch_reserved_gib=torch.cuda.max_memory_reserved(self.env.device)/2**30
                               if str(self.env.device).startswith('cuda') else 0.)
            self.iteration += 1
            self.samples += self.cfg.horizon * (self.cfg.total_envs or self.cfg.num_envs)
            metrics.update(iteration=self.iteration, samples=self.samples, seconds=time.monotonic()-start,
                rank=self.cfg.rank, local_samples=self.cfg.horizon*self.cfg.num_envs,
                mean_step_reward=float(data['reward'].mean()), episodes=len(episodes), per_terrain=terrain_statistics(episodes),
                terrain_level_counts=torch.bincount(self.env.level, minlength=6).tolist())
            with (self.output / 'metrics.jsonl').open('a') as f:
                f.write(json.dumps(metrics) + '\n')
            with (self.output / 'episodes.jsonl').open('a') as f:
                for ep in episodes:
                    f.write(json.dumps(dict(iteration=self.iteration, **ep)) + '\n')
            if self.cfg.rank == 0:
                print(json.dumps(metrics), flush=True)
            if self.iteration == 1 or self.iteration % save_interval == 0:
                self.save(self.output / f'checkpoint_{self.iteration:06d}.pt')
        self.save(self.output / 'last.pt')
