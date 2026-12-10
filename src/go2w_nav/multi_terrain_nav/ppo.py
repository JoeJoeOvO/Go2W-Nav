"""PPO with 10 Hz deduplicated uint8 occupancy storage, BF16 autocast, and explicit terminal bootstraps."""
import json
import time
from dataclasses import asdict
import torch
from torch.distributions import Normal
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


def terrain_statistics(episodes, group_by=('terrain',)):
    """Aggregate completed navigation segments (legacy: complete episodes)."""
    result = {}
    for episode in episodes:
        key = '|'.join(str(episode.get(field, 'legacy')) for field in group_by)
        row = result.setdefault(key, dict(episodes=0, successes=0, failures=0, timeouts=0,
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


def task_statistics(episodes):
    """Count complete curriculum tasks, never intermediate goal successes."""
    result = {}
    for ep in episodes:
        if 'task_complete' not in ep or not ep.get('episode_end', False):
            continue
        row = result.setdefault(ep['terrain'],dict(tasks=0,successes=0,failures=0,timeouts=0))
        row['tasks'] += 1
        row['successes'] += int(ep['task_complete'])
        row['failures'] += int(ep['failure'])
        row['timeouts'] += int(ep['timeout'])
    for row in result.values():
        row['success_rate'] = row['successes']/row['tasks']
    return result


class PlannerPPO:
    def __init__(self, env, output, ae_checkpoint, ae_sha256):
        self.env, self.cfg, self.output = env, env.config, output
        self.latent_dim = int(ae_checkpoint.get("latent_dim", 16))
        self.policy = LatentActorCritic(self.latent_dim, 3*self.latent_dim if self.cfg.conditional_flow else 0, self.cfg.state_dependent_std).to(env.device)
        if self.cfg.action_mapping == "flow":
            torch.nn.init.zeros_(self.policy.actor.weight)
            torch.nn.init.zeros_(self.policy.actor.bias)
            with torch.no_grad():
                if not self.cfg.state_dependent_std:
                    self.policy.log_std.zero_()
        if multi.active():
            for tensor in self.policy.state_dict().values():
                torch.distributed.broadcast(tensor, src=0)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=self.cfg.learning_rate)
        self.ae_checkpoint, self.ae_sha256 = ae_checkpoint, ae_sha256
        self.iteration, self.samples = 0, 0
        self.flow = None
        self.flow_artifact = None
        self.flow_sha256 = None
        self.support = None
        self.support_artifact = None
        self.visual = torch.zeros(self.cfg.num_envs, 128, device=env.device)
        self.versions = torch.full_like(env.scan_version, -1)
        self.use_bf16 = str(env.device).startswith('cuda') and torch.cuda.is_bf16_supported()

    def configure_flow(self, artifact=None, sha256=None):
        if self.cfg.action_mapping != 'flow':
            return
        import hashlib
        from pathlib import Path
        from go2w_nav.terrain_free_loco.latent_flow.model import LatentFlow
        if artifact is None:
            path = Path(self.cfg.flow_path)
            sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
            artifact = torch.load(path, map_location='cpu', weights_only=False)
        if artifact['config']['ae_sha256'] != self.ae_sha256 or artifact['latent_dim'] != self.latent_dim:
            raise ValueError('Flow/AE provenance or dimension mismatch')
        self.flow_artifact, self.flow_sha256 = artifact, sha256
        if self.cfg.conditional_flow:
            from go2w_nav.terrain_free_loco.latent_flow.conditional import ConditionalLatentFlow
            if artifact['architecture']['history_length'] != 3 or artifact['config']['step_dt'] != self.env.dt:
                raise ValueError('Conditional history length or dt mismatch')
            state = artifact['model']
            self.flow = ConditionalLatentFlow(*(state[k] for k in ['mean', 'std', 'history_mean', 'history_std']),
                **artifact['architecture']).to(self.env.device)
            if 'planner_initial_history' not in artifact:
                with torch.no_grad():
                    neutral = self.env.decoder.encode(torch.zeros(1,16,device=self.env.device))
                artifact = dict(artifact, planner_initial_history=neutral.repeat(3,1).cpu(),
                                planner_history_initialization='new AE encoded zero action, repeated; no physical warmup')
                self.flow_artifact = artifact
            initial = artifact['planner_initial_history'].to(self.env.device)
            if initial.shape != (3, self.latent_dim) or not torch.isfinite(initial).all():
                raise ValueError('Invalid initial latent history')
            self.env.initial_latent_history.copy_(initial)
            self.env.latent_history[:] = initial
        else:
            self.flow = LatentFlow(artifact['model']['mean'], artifact['model']['std'],
                                  artifact['layers'], artifact['hidden']).to(self.env.device)
        self.flow.load_state_dict(artifact['model'])
        self.flow.eval().requires_grad_(False)

    def flow_coordinates(self, raw):
        raw = raw.float()
        if self.cfg.flow_activation == 'identity':
            return raw
        bound = self.cfg.flow_bound
        if self.cfg.flow_activation == 'gaussian_weighted':
            # Clamp only the numerically underflowed tails to avoid inf * 0.
            x = (raw / self.cfg.flow_gaussian_scale).clamp(-30., 30.)
            return bound * x * torch.exp(0.5 * (1. - x.square()))
        return bound * torch.tanh(raw / bound) if bound > 0 else raw

    def map_latent(self, raw):
        if self.cfg.action_mapping == 'direct':
            return raw.tanh()
        if self.flow is None:
            raise RuntimeError('Flow not configured')
        z = (self.flow.inverse(self.flow_coordinates(raw), self.env.latent_history)
             if self.cfg.conditional_flow else self.flow.inverse(self.flow_coordinates(raw)))
        if not torch.isfinite(z).all():
            raise FloatingPointError('Nonfinite inverse Flow output')
        return z

    def configure_support(self, artifact=None):
        if self.cfg.latent_support_weight == 0:
            return
        from .latent_support import LatentSupport
        if artifact is None:
            if not self.cfg.latent_support_path:
                raise ValueError('SLSR enabled but no calibrated support artifact supplied')
            artifact = torch.load(self.cfg.latent_support_path, map_location='cpu', weights_only=False)
        if artifact['ae_sha256'] != self.ae_sha256:
            raise ValueError('SLSR bank and frozen AE hash mismatch')
        if artifact["bank"].shape[1] != self.latent_dim:
            raise ValueError("SLSR and Planner latent dimensions differ")
        self.support_artifact = artifact
        from .cluster_support import ClusterSupport
        support_class = ClusterSupport if artifact.get("method") == "cluster_balls" else LatentSupport
        self.support = support_class(artifact, self.env.device)

    def _encode_visual(self, occ_batch):
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=self.use_bf16):
            return self.policy.visual(occ_batch).float()

    @torch.no_grad()
    def prediction(self, obs):
        changed = self.versions != self.env.scan_version
        if changed.any():
            for ids in changed.nonzero(as_tuple=False).flatten().split(self.cfg.sensor_batch_size):
                self.visual[ids] = self._encode_visual(obs['occ'][ids])
            self.versions[changed] = self.env.scan_version[changed]
        return self.policy(obs, self.visual)

    @torch.no_grad()
    def _value_subset(self, obs, ids):
        changed = self.versions[ids] != self.env.scan_version[ids]
        if changed.any():
            stale = ids[changed]
            for chunk in stale.split(self.cfg.sensor_batch_size):
                self.visual[chunk] = self._encode_visual(obs['occ'][chunk])
            self.versions[stale] = self.env.scan_version[stale]
        _, value = self.policy.forward_tensors(obs['proprio'][ids], obs['goal'][ids], self.visual[ids])
        return value.float()

    def _choose_occ_storage(self, env):
        n = self.cfg.num_envs
        h = self.cfg.horizon
        est_frames = max(n, int(n * (h / 5.0 + 3.0)))
        occ_shape = env.occ.shape[1:]
        frame_bytes = int(env.occ[0].numel())
        if str(env.device).startswith('cuda'):
            free_bytes, _ = torch.cuda.mem_get_info(env.device)
            if free_bytes > est_frames * frame_bytes + 3 * (2**30):
                return env.device, False, est_frames, occ_shape
            return torch.device('cpu'), True, est_frames, occ_shape
        return torch.device('cpu'), False, est_frames, occ_shape

    @torch.no_grad()
    def collect(self):
        cfg, env = self.cfg, self.env
        dev = env.device
        n = cfg.num_envs
        h = cfg.horizon
        occ_device, use_pinned, cap, occ_shape = self._choose_occ_storage(env)
        occ_buf = torch.empty((cap, *occ_shape), dtype=torch.uint8, device=occ_device, pin_memory=use_pinned)
        total_unique = 0
        last_ver = torch.full((n,), -1, dtype=env.scan_version.dtype, device=dev)
        cur_uid = torch.zeros(n, dtype=torch.long, device=dev)

        def record_occ():
            nonlocal occ_buf, total_unique
            changed = last_ver != env.scan_version
            if not changed.any():
                return
            ids = changed.nonzero(as_tuple=False).flatten()
            m = len(ids)
            if total_unique + m > len(occ_buf):
                new_cap = max(len(occ_buf) * 2, total_unique + m + n)
                grown = torch.empty((new_cap, *occ_shape), dtype=torch.uint8, device=occ_device, pin_memory=use_pinned)
                grown[:total_unique].copy_(occ_buf[:total_unique])
                occ_buf = grown
            frames = env.occ[ids]
            if occ_device == dev:
                occ_buf[total_unique:total_unique + m].copy_(frames)
            else:
                occ_buf[total_unique:total_unique + m].copy_(frames, non_blocking=False)
            cur_uid[ids] = torch.arange(total_unique, total_unique + m, device=dev)
            last_ver[ids] = env.scan_version[ids]
            total_unique += m

        obs = env.observe()
        distribution, value = self.prediction(obs)
        occ_uid = torch.empty((h, n), dtype=torch.long, device=dev)
        proprio_buf = torch.empty((h, *obs['proprio'].shape), dtype=obs['proprio'].dtype, device=dev)
        goal_buf = torch.empty((h, *obs['goal'].shape), dtype=obs['goal'].dtype, device=dev)
        rows = {k: [] for k in ('raw', 'logprob', 'value', 'next_value', 'reward', 'terminated', 'done')}
        episodes = []
        regularization = {}
        reward_components = {}

        flow_stats = torch.zeros(6, device=dev)
        for t in range(h):
            record_occ()
            occ_uid[t].copy_(cur_uid)
            proprio_buf[t].copy_(obs['proprio'])
            goal_buf[t].copy_(obs['goal'])
            raw = distribution.sample()
            rows['raw'].append(raw)
            rows['logprob'].append(distribution.log_prob(raw).sum(-1))
            rows['value'].append(value)
            latent = self.map_latent(raw)
            if self.flow is not None:
                w = self.flow_coordinates(raw)
                flow_stats += torch.stack((w.square().mean(), (w.abs()>3).float().mean(),
                    (latent.abs()>=1).any(-1).float().mean(), distribution.scale.mean(),
                    raw.square().mean(), (w.abs()>2.9).float().mean()))
            next_obs, reward, terminated, done, info, success = env.step(latent)
            rows['reward'].append(reward)
            rows['terminated'].append(terminated)
            rows['done'].append(done)
            episodes.extend(info)
            for name, component in getattr(env, 'reward_components', {}).items():
                reward_components[name] = reward_components.get(name,0.)+component
            for name, cost in getattr(env, 'reward_terms', {}).items():
                regularization[name] = regularization.get(name, 0.) + cost

            if t == h - 1:
                _, next_value = self.prediction(next_obs)
                rows['next_value'].append(next_value)
                env.finish_episodes(done, success)
            else:
                timeout = done & ~terminated
                boot_ids = timeout.nonzero(as_tuple=False).flatten() if timeout.any() else None
                boot_val = self._value_subset(next_obs, boot_ids) if boot_ids is not None else None
                any_done = bool(done.any().item())
                if any_done:
                    env.finish_episodes(done, success)
                    obs = env.observe()
                else:
                    obs = next_obs
                distribution, next_step_value = self.prediction(obs)
                if boot_ids is not None:
                    next_value = next_step_value.clone()
                    next_value[boot_ids] = boot_val
                else:
                    next_value = next_step_value
                rows['next_value'].append(next_value)
                value = next_step_value

        self.flow_metrics = dict(zip(('flow_w_second_moment', 'flow_w_abs_gt3_fraction',
            'flow_z_saturation_fraction', 'flow_policy_std_mean', 'flow_raw_second_moment',
            'flow_w_abs_gt2p9_fraction'), (flow_stats/h).tolist())) if self.flow is not None else {}
        self.collection_reward_components = {k:float(v/h) for k,v in reward_components.items()}
        self.collection_regularization = {k: float(v / h) for k, v in regularization.items()}
        data = {k: torch.stack(v) for k, v in rows.items() if v}
        data['occ_uid'] = occ_uid
        data['proprio'] = proprio_buf
        data['goal'] = goal_buf
        advantage, returns = generalized_advantage(data['reward'], data['value'], data['next_value'],
            data['terminated'], data['done'], cfg.gamma, cfg.gae_lambda)
        moments = multi.summed(torch.stack((advantage.double().sum(), advantage.double().square().sum(),
            advantage.new_tensor(advantage.numel(), dtype=torch.float64))))
        mean = moments[0] / moments[2]
        std = (moments[1] / moments[2] - mean.square()).clamp_min(1e-16).sqrt()
        data['advantage'] = ((advantage - mean) / std).float()
        data['returns'] = returns
        flat = {k: v.flatten(0, 1) for k, v in data.items()}
        flat['unique_occ'] = occ_buf[:total_unique]
        return flat, episodes

    def update(self, data):
        cfg = self.cfg
        dev = self.env.device
        unique_occ = data['unique_occ']
        occ_uid = data['occ_uid']
        num_unique = len(unique_occ)
        order = torch.argsort(occ_uid)
        counts = torch.bincount(occ_uid, minlength=num_unique)
        offsets = torch.zeros(num_unique + 1, dtype=torch.long, device=dev)
        offsets[1:] = counts.cumsum(0)

        proprio = data['proprio']
        goal = data['goal']
        raw_all = data['raw']
        logprob_all = data['logprob']
        advantage_all = data['advantage']
        returns_all = data['returns']

        if cfg.latent_support_weight > 0 and self.support is None:
            raise RuntimeError("Configure calibrated SLSR before updating")
        support_metrics = torch.zeros(6, device=dev)
        metrics, stop = [], False
        # Equal number of logical minibatches per rank; unique-frame grouping avoids 5x duplicate CNN compute.
        global_min_u = multi.min_int(num_unique, dev)
        groups = max(1, min(cfg.minibatches, global_min_u))
        summary = torch.zeros(4, device=dev)
        for _ in range(cfg.epochs):
            for u_group in torch.randperm(num_unique, device=dev).tensor_split(groups):
                mb_transitions = int(counts[u_group].sum().item())
                count = multi.summed(torch.tensor(float(mb_transitions), device=dev))
                self.optimizer.zero_grad(set_to_none=True)
                sums = torch.zeros(4, device=dev)
                support_sums = torch.zeros(6, device=dev)
                for u_ids in u_group.split(cfg.batch_size):
                    u_counts = counts[u_ids]
                    total_m = int(u_counts.sum().item())
                    if total_m == 0:
                        continue
                    local_map = torch.repeat_interleave(
                        torch.arange(len(u_ids), device=dev), u_counts
                    )
                    frame_starts = offsets[u_ids]
                    cum = u_counts.cumsum(0) - u_counts
                    intra = torch.arange(total_m, device=dev) - torch.repeat_interleave(cum, u_counts)
                    t_idx = order[torch.repeat_interleave(frame_starts, u_counts) + intra]

                    occ_mb = unique_occ[u_ids.to(unique_occ.device)].to(dev, non_blocking=True)
                    with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=self.use_bf16):
                        vis = self.policy.visual(occ_mb)
                        vis_rep = vis[local_map]
                        distribution, value = self.policy.distribution_tensors(proprio[t_idx], goal[t_idx], vis_rep)
                    mean = distribution.mean
                    logprob = distribution.log_prob(raw_all[t_idx]).sum(-1)
                    logratio = logprob - logprob_all[t_idx]
                    ratio = logratio.exp()
                    adv = advantage_all[t_idx]
                    surrogate = torch.minimum(ratio * adv, ratio.clamp(1-cfg.clip, 1+cfg.clip) * adv)
                    value_loss = (value - returns_all[t_idx]).square().mean()
                    entropy = distribution.entropy().sum(-1).mean()
                    loss = -surrogate.mean() + .5 * value_loss - cfg.entropy_weight * entropy
                    if self.support is not None:
                        support_loss, diagnostics = self.support(mean, distribution.scale)
                        loss = loss + cfg.latent_support_weight * support_loss
                        support_sums[:5] += diagnostics * total_m
                        support_sums[5] += total_m
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Nonfinite PPO loss')
                    (loss * (total_m / count)).backward()
                    sums += torch.stack((loss.detach(), value_loss.detach(), entropy.detach(),
                        ((ratio - 1) - logratio).mean().detach())) * total_m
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
                support_metrics += support_sums
                metrics.append([*summary.tolist(), float(grad)])
            if stop:
                break
        self.versions.fill_(-1)
        values = torch.tensor(metrics).mean(0).tolist() if metrics else [0.] * 5
        result = dict(zip(('loss', 'value_loss', 'base_normal_entropy', 'approx_kl', 'grad_norm'), values))
        result.update(optimizer_steps=len(metrics), kl_early_stop=stop, final_kl=float(summary[3]),
                      unique_occ_frames=int(num_unique))
        if self.support is not None:
            support_metrics = multi.summed(support_metrics)
            averages = (support_metrics[:5] / support_metrics[5].clamp_min(1)).tolist()
            result.update(dict(zip(('latent_support_loss', 'latent_ood_mean', 'latent_ood_sample',
                                    'latent_distance_ratio_mean', 'latent_distance_ratio_sample'), averages)))
            result['latent_support_weighted_loss'] = averages[0] * cfg.latent_support_weight
        return result

    def save(self, path):
        checkpoint = dict(policy=self.policy.state_dict(), optimizer=self.optimizer.state_dict(),
            iteration=self.iteration, samples=self.samples, config=asdict(self.cfg),
            autoencoder=self.ae_checkpoint, ae_sha256=self.ae_sha256,
            terrain_levels=self.env.level.cpu(), curriculum_episodes=self.env.episodes.cpu(),
            curriculum_wins=self.env.wins.cpu(), torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            flow=self.flow_artifact, flow_sha256=self.flow_sha256,
            action_interface=self.env.interface, format_version=1, latent_support=self.support_artifact)
        if self.env.goal_tasks is not None:
            checkpoint['goal_curriculum'] = {k:getattr(self.env.goal_tasks,k).cpu() for k in self.env.goal_tasks.fields}
        temporary = path.with_suffix('.tmp')
        torch.save(checkpoint, temporary)
        temporary.replace(path)

    def restore(self, checkpoint):
        if checkpoint['ae_sha256'] != self.ae_sha256:
            raise ValueError('Resume decoder hash mismatch')
        saved_config = dict(checkpoint['config'])
        saved_config.setdefault('navigation_version', 1)
        if asdict(PlannerConfig(**saved_config)) != asdict(self.cfg):
            raise ValueError('Resume config mismatch; use the saved config unchanged')
        self.policy.load_state_dict(checkpoint['policy'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.iteration, self.samples = checkpoint['iteration'], checkpoint['samples']
        for key, field in [('terrain_levels', 'level'), ('curriculum_episodes', 'episodes'), ('curriculum_wins', 'wins')]:
            getattr(self.env, field).copy_(checkpoint[key].to(self.env.device))
        if self.env.goal_tasks is not None:
            for k in self.env.goal_tasks.fields:
                getattr(self.env.goal_tasks,k).copy_(checkpoint['goal_curriculum'][k].to(self.env.device))
        torch.set_rng_state(checkpoint['torch_rng'].cpu())
        if checkpoint['cuda_rng'] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in checkpoint['cuda_rng']])
        self.env.reset(self.env.ids)  # Simulator trajectories are intentionally restarted.
        self.versions.fill_(-1)

    def train(self, iterations, save_interval=100):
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
            metrics.update(self.flow_metrics)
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
                per_terrain_task=task_statistics(episodes),
                navigation_stage_counts=(torch.bincount(self.env.goal_tasks.stage,minlength=5).tolist() if self.env.goal_tasks is not None else []),
                collision_failures=sum(ep.get('collision_failure',False) for ep in episodes),
                boundary_violations=sum(ep.get('boundary_violation',False) for ep in episodes),
                terrain_level_counts=torch.bincount(self.env.level, minlength=6).tolist(),
                per_terrain_level=terrain_statistics(episodes, ('terrain', 'level')),
                per_goal_type=terrain_statistics(episodes, ('terrain', 'goal_type', 'cross_terrain')),
                per_navigation_stage=terrain_statistics(episodes, ('navigation_stage', 'terrain')),
                completed_tasks=sum(ep.get('task_complete',False) for ep in episodes),
                reward_components=self.collection_reward_components,
                regularization_costs=self.collection_regularization)
            with (self.output / 'metrics.jsonl').open('a') as f:
                f.write(json.dumps(metrics) + '\n')
            with (self.output / 'episodes.jsonl').open('a') as f:
                for ep in episodes:
                    f.write(json.dumps(dict(iteration=self.iteration, **ep)) + '\n')
            if self.cfg.rank == 0:
                print(json.dumps(metrics), flush=True)
            if self.iteration % save_interval == 0:
                self.save(self.output / 'last.pt')
                self.save(self.output / f'checkpoint_{self.iteration:06d}.pt')
        self.save(self.output / 'last.pt')
