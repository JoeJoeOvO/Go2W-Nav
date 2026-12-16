"""Collect decisions and option transitions independently of PPO updates."""

import torch

from go2w_nav.planner.skill_interface.contracts import SKILL_NAMES

from .smdp import option_advantage
from .storage import ObservationStore


class Rollout(ObservationStore):
    @torch.no_grad()
    def collect(self):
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
            if t >= args.horizon:
                stats["extra_ticks"] = result["ticks"].sum()
            free = allowed.sum(-1) > 1
            stats["free"] = free.sum()
            for i, name in enumerate(SKILL_NAMES):
                selected = action["skill"] == i
                stats[name + "_legal"] = (free & allowed[:, i]).sum()
                stats[name + "_selected"] = (free & selected).sum()
                stats[name + "_ticks"] = (selected * result["ticks"]).sum()
            for key, v in stats.items():
                self.stats[key] = self.stats.get(key, 0) + v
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
        return data
