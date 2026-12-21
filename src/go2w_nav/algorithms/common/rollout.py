"""Collect decisions and option transitions independently of PPO updates."""

import torch

from go2w_nav.planner.skill_interface.contracts import SKILL_NAMES
from go2w_nav.planner.skill_interface.gait3 import GAIT3_SKILL_NAMES

from .smdp import option_advantage
from .storage import ObservationStore
from .stream import OptionStream, completed_option_advantage


class Rollout(ObservationStore):
    def _accumulate_step_stats(self, action, allowed, result, stats, extra=False):
        mixed = getattr(self.env, "mixed", False)

        def total(values):
            return values.reshape(self.env.family_count, -1).sum(1) if mixed else values.sum()

        if extra:
            stats["extra_ticks"] = total(result["ticks"])
        free = allowed.sum(-1) > 1
        stats["free"] = total(free)
        is_gait3 = getattr(self.model, "skill_set", "default") == "gait3"
        names = GAIT3_SKILL_NAMES if is_gait3 else SKILL_NAMES
        for i, name in enumerate(names):
            selected = action["skill"] == i
            stats[name + "_legal"] = total(free & allowed[:, i])
            stats[name + "_selected"] = total(free & selected)
            stats[name + "_ticks"] = total(selected * result["ticks"])
        if is_gait3:
            gait_sel = action["skill"] < 3
            stats["gait_legal"] = total(free & allowed[:, :3].any(-1))
            stats["gait_selected"] = total(free & gait_sel)
            stats["gait_ticks"] = total(gait_sel * result["ticks"])
        if mixed:
            stats["gate_first"] = total((result["stage_before"] == 0) & (result["gates_passed"] > 0))
            for k in range(6):
                at = result["level"] == k
                stats[f"episodes_l{k}"] = total(at & result["done"])
                stats[f"wins_l{k}"] = total(at & result["won"])
            if not hasattr(self, "group_stats"):
                self.group_stats = {}
        counters = self.group_stats if mixed else self.stats
        for key, value in stats.items():
            counters[key] = counters.get(key, 0) + value

    @torch.no_grad()
    def _collect_streaming(self, stream):
        env, args = self.env, self.args
        h = args.horizon
        storage = None
        events = []
        values = []
        for t in range(h):
            obs, pred = self.predict(False, cache_packed=True)
            allowed = env.skills.allowed()
            action = self.model.sample(obs, allowed, prediction=pred)
            if stream is None:
                stream = OptionStream(
                    obs,
                    self.packed_cache,
                    gamma=args.gamma,
                    max_cmd=action["raw_command"].shape[-1],
                    num_skills=allowed.shape[-1],
                )
            if storage is None:
                storage = stream.allocate(h)
            values.append(action["value"])
            stream.begin(obs, self.packed_cache, action, allowed, self.policy_version)
            reward, result, stats = env.step(action["skill"], action["command"])
            events.append(result)
            next_decision = ~env.skills.busy
            self.size = stream.finish_tick(
                storage,
                self.frames,
                self.size,
                t,
                reward,
                result["done"],
                next_decision,
                self.policy_version,
                h,
            )
            self._accumulate_step_stats(action, allowed, result, stats, extra=False)
        _, last = self.predict(False)
        done = storage["done"]
        next_values = torch.stack(values[1:] + [last[-1]]).masked_fill(done, 0.0)
        valid = storage["valid"]
        adv, returns = completed_option_advantage(
            storage["reward"],
            storage["value"],
            next_values,
            done,
            valid,
            storage["duration"],
            storage["policy_age"],
            args.gamma,
            args.gae_lambda,
        )
        train_keys = (
            "proprio",
            "goal",
            "scan_delta",
            "occ_id",
            "allowed",
            "skill",
            "raw_command",
            "command_mask",
            "log_prob",
            "value",
        )
        data = {k: storage[k][valid] for k in train_keys}
        data.update(adv=adv[valid], returns=returns[valid], duration=storage["duration"][valid].to(adv.dtype))
        carried = (storage["policy_age"][valid] > 0).sum()
        self.stats.update(
            decisions=valid.sum(),
            duration_sum=data["duration"].sum(),
            occ_unique=valid.new_tensor(self.size, dtype=torch.long),
            carried_options=carried,
            extra_ticks=valid.new_zeros((), dtype=torch.long),
        )
        end, agent = valid.nonzero(as_tuple=True)
        if getattr(env, "mixed", False):
            self.stats.update({k: v.sum() for k, v in self.group_stats.items()})
            self.group_stats["decisions"] = valid.reshape(h, -1, env.course.size).sum((0, 2))
            self.group_stats["duration_sum"] = (storage["duration"] * valid).reshape(h, -1, env.course.size).sum((0, 2))
            data["sample_uses"] = torch.zeros_like(agent, dtype=torch.int32)
        terminal = done[end, agent]
        self.transitions = {
            "terrain": env.config.terrain,
            "version": self.policy_version,
            "env": agent,
            "valid": valid,
            "start": end - storage["duration"][valid] + 1,
            "next_index": (end + 1).masked_fill(terminal, -1),
            "option_reward": storage["reward"][valid],
            "duration": data["duration"],
            "terminal": terminal,
            "bootstrap": next_values[end, agent],
            "log_prob": data["log_prob"],
        }
        for key in ("won", "outside", "pit", "fall", "timeout", "level", "layout"):
            self.transitions[key] = torch.stack([event[key] for event in events])[end, agent]
        if getattr(env, "mixed", False):
            self.transitions["terrain"] = "mixed16"
            self.transitions["terrain_id"] = env.course.family[agent]
        self.stream = stream
        return data

    @torch.no_grad()
    def collect(self, *, stream=None):
        if self.args.lookahead == 0:
            return self._collect_streaming(stream)
        env, args = self.env, self.args
        rows = []
        events = []
        values, rewards, dones, decisions = [], [], [], []
        for t in range(args.horizon + args.lookahead):
            obs, pred = self.predict(t < args.horizon)
            allowed = env.skills.allowed()
            action = self.model.sample(obs, allowed, prediction=pred)
            available = ~env.skills.busy
            decisions.append(available)
            values.append(action["value"])
            if t < args.horizon:
                rows.append(
                    dict(
                        proprio=obs["proprio"],
                        goal=obs["goal"],
                        scan_delta=obs["scan_delta"],
                        occ_id=self.indices.clone(),
                        allowed=allowed,
                        **action,
                    )
                )
            reward, result, stats = env.step(action["skill"], action["command"])
            rewards.append(reward)
            dones.append(result["done"])
            events.append(result)
            self._accumulate_step_stats(action, allowed, result, stats, extra=(t >= args.horizon))
        _, last = self.predict(False)
        done = torch.stack(dones)
        next_values = torch.stack(values[1:] + [last[-1]]).masked_fill(done, 0.0)
        next_decisions = torch.stack(decisions[1:] + [~env.skills.busy])
        interval_reward = torch.empty_like(next_values)
        adv, returns, valid, duration = option_advantage(
            torch.stack(rewards),
            torch.stack(values),
            next_values,
            done,
            torch.stack(decisions),
            next_decisions,
            args.gamma,
            args.gae_lambda,
            transitions=interval_reward,
        )
        h = args.horizon
        mask = valid[:h]
        data = {k: torch.stack([row[k] for row in rows])[mask] for k in rows[0]}
        data.update(adv=adv[:h][mask], returns=returns[:h][mask], duration=duration[:h][mask])
        self.stats.update(
            decisions=mask.sum(),
            duration_sum=duration[:h][mask].sum(),
            occ_unique=mask.new_tensor(self.size, dtype=torch.long),
        )
        # Kept out of actor inputs. The next boundary is either a decision or a
        # terminal event. Never reference a reset as a terminal successor.
        start, agent = mask.nonzero(as_tuple=True)
        end = start + data["duration"].long() - 1
        terminal = done[end, agent]
        self.transitions = {
            "terrain": env.config.terrain,
            "version": self.policy_version,
            "env": agent,
            "valid": mask,
            "start": start,
            "next_index": (end + 1).masked_fill(terminal, -1),
            "option_reward": interval_reward[:h][mask],
            "duration": data["duration"],
            "terminal": terminal,
            "bootstrap": next_values[end, agent],
            "log_prob": data["log_prob"],
        }
        for key in ("won", "outside", "pit", "fall", "timeout", "level", "layout"):
            self.transitions[key] = torch.stack([event[key] for event in events])[end, agent]
        self.stats.setdefault("extra_ticks", mask.new_zeros((), dtype=torch.long))
        if getattr(env, "mixed", False):
            self.transitions["terrain"] = "mixed16"
            self.transitions["terrain_id"] = env.course.family[agent]
        self.stream = stream
        return data
