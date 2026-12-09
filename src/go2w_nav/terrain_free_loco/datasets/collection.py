"""Frozen-expert collection. Import simulator-dependent code after AppLauncher."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

TASKS = {k: f"Go2W-Nav-{k.title()}-v0" for k in ("gait", "climb", "jump")}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def collect(args):
    import gymnasium as gym
    from isaaclab.utils.io import dump_yaml
    from go2w_nav.terrain_free_loco.tasks import configs
    from go2w_nav.common.rl.modules import ActorCritic
    from go2w_nav.common.rl.isaac_wrapper import RslRlVecEnvWrapper

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    task = TASKS[args.skill]
    # Training task sampling preserves the skill's command coverage and Jump's
    # reference-state recovery distribution. This is NOT a success benchmark.
    cfg, agent = configs(task, play=False)
    cfg.seed = args.seed
    cfg.sim.device = args.device
    cfg.scene.num_envs = args.num_envs
    cfg.observations.policy.enable_corruption = False
    cfg.observations.critic.enable_corruption = False
    for command in vars(cfg.commands).values():
        if hasattr(command, 'debug_vis'):
            command.debug_vis = False
    if args.skill == 'jump':
        # Datasets keep the nominal motion allocation; adaptive replay is a training-only device.
        cfg.commands.parkour.adaptive_flat_sampling = False
    if args.skill == 'climb':
        # Retain all 36 difficulty levels across the 75% Rough / 25% HighPlatform column layout.
        cfg.scene.terrain.terrain_generator.num_cols = 40
        cfg.scene.terrain.max_init_terrain_level = 35
        cfg.scene.terrain.terrain_generator.curriculum = True
        cfg.curriculum.terrain_levels = None
    from go2w_nav.common.skill_components.unitree_actuators import UnitreeActuatorCfg, UnitreeActuator
    for name, motor in cfg.scene.robot.actuators.items():
        if not isinstance(motor, UnitreeActuatorCfg) or (motor.min_delay, motor.max_delay) != (1, 4):
            raise ValueError(f'{name}: expected UnitreeActuatorCfg with delay 1..4')
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    if state['task'] != task:
        raise ValueError('Checkpoint/task mismatch')
    clip = state['cfg'].get('clip_actions')
    env = RslRlVecEnvWrapper(gym.make(task, cfg=cfg), clip_actions=clip)
    obs = env.get_observations()
    policy_cfg = dict(state['cfg']['policy'])
    policy_cfg.pop('class_name')
    policy = ActorCritic(obs, state['cfg']['obs_groups'], env.num_actions, **policy_cfg).to(args.device)
    policy.load_state_dict(state['model_state_dict'], strict=True)
    policy.eval().requires_grad_(False)
    base = env.unwrapped
    robot = base.scene['robot']
    actuator_audit = {}
    reference_lags = None
    for name, motor in robot.actuators.items():
        if not isinstance(motor, UnitreeActuator):
            raise ValueError(f'{name}: runtime actuator is not UnitreeActuator')
        lags = motor.positions_delay_buffer.time_lags
        if not ((lags >= 1) & (lags <= 4)).all():
            raise ValueError(f'{name}: unexpected runtime delays')
        if reference_lags is not None and not torch.equal(lags, reference_lags):
            raise ValueError('Actuator delays are not aligned')
        reference_lags = lags.clone()
        actuator_audit[name] = {'class': type(motor).__name__, 'time_lags': lags.cpu().tolist()}
    print('UNITREE_RUNTIME_VERIFIED', actuator_audit, flush=True)
    interface = []
    for name in base.action_manager.active_terms:
        term = base.action_manager.get_term(name)
        def value(x):
            if torch.is_tensor(x):
                x = x.detach().cpu()
                if x.ndim == 2:
                    if not torch.allclose(x, x[:1].expand_as(x)):
                        raise ValueError('Per-environment action interface differs')
                    x = x[0]
                return x.tolist()
            return x
        interface.append(dict(name=name, type=type(term).__name__, joints=term._joint_names,
                              scale=value(term._scale), offset=value(term._offset)))
    dump_yaml(str(output / 'env.yaml'), cfg)
    manifest = dict(schema_version=1, skill=args.skill, task=task, checkpoint=str(args.checkpoint),
        checkpoint_sha256=sha256(args.checkpoint), seed=args.seed, num_envs=args.num_envs,
        steps=args.steps, action_dim=env.num_actions, step_dt=base.step_dt,
        actuator_audit=actuator_audit, action_interface=interface, clip_actions=clip, torch=torch.__version__,
        profile='training-distribution, deterministic mean actions, observation noise disabled',
        jump_reset_note='Includes reference-initialized recovery episodes; not all jumps start from ground',
        split_note='Fixed environment streams: 70% train, 15% validation, remainder test; no episode crosses splits',
        phase_labels={'0':'other/approach', '1':'jump active before air', '2':'jump airborne', '3':'jump after touchdown', '4':'rolling-only'},
        samples=0, shards=[], complete=False)
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    ids = torch.arange(env.num_envs, device=args.device)
    episode = torch.zeros_like(ids)
    age = torch.zeros_like(ids)
    # Random stream split independent of terrain/skill assignment.
    order = np.random.default_rng(args.seed).permutation(env.num_envs)
    split = np.full(env.num_envs, 2, np.int8)
    split[order[:max(1, int(.7*env.num_envs))]] = 0
    split[order[max(1, int(.7*env.num_envs)):max(2, int(.85*env.num_envs))]] = 1
    batches = []
    episodes = []
    def cpu(x):
        return x.detach().cpu().numpy().copy()
    def flush():
        if not batches:
            return
        data = {key: np.concatenate([b[key] for b in batches]) for key in batches[0]}
        filename = f'actions_{len(manifest["shards"]):04d}.npz'
        np.savez_compressed(output / filename, **data)
        manifest['shards'].append(dict(file=filename, samples=len(data['actions']), sha256=sha256(output / filename)))
        manifest['samples'] += len(data['actions'])
        batches.clear()
        (output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
        print(f'COLLECT_PROGRESS {args.skill} samples={manifest["samples"]}', flush=True)
    with torch.inference_mode():
        for step in range(args.steps):
            actions = policy.act_inference(obs)
            if not torch.isfinite(actions).all():
                raise ValueError('Nonfinite expert action')
            command_name = 'parkour' if args.skill == 'jump' else 'base_velocity'
            command = base.command_manager.get_term(command_name)
            phase = torch.zeros_like(ids)
            motion = torch.full_like(ids, -1)
            mode = torch.full_like(ids, -1)
            if args.skill == 'jump':
                phase[command.active] = 1
                phase[command.active & command.air_seen & ~command.touchdown_seen] = 2
                phase[command.touchdown_seen] = 3
                phase[command.locomotion_only] = 4
                motion = command.motion_ids
                mode = command.reset_mode
            record = dict(actions=cpu(actions), policy_obs=cpu(policy.get_actor_obs(obs)),
                command=cpu(command.command), env_id=cpu(ids), episode_id=cpu(episode),
                episode_step=cpu(age), split=split, phase=cpu(phase).astype(np.int8),
                motion_id=cpu(motion), reset_mode=cpu(mode),
                root_position=cpu(robot.data.root_pos_w-base.scene.env_origins),
                root_velocity=cpu(robot.data.root_lin_vel_b),
                joint_pos=cpu(robot.data.joint_pos), joint_vel=cpu(robot.data.joint_vel))
            if args.skill == 'climb':
                record['terrain_level'] = cpu(base.scene.terrain.terrain_levels)
            obs, reward, done, extra = env.step(actions)
            record['reward'] = cpu(reward)
            record['terminated'] = cpu(base.termination_manager.terminated)
            record['truncated'] = cpu(base.termination_manager.time_outs)
            for key, array in record.items():
                if np.issubdtype(array.dtype, np.floating) and not np.isfinite(array).all():
                    raise ValueError(f'Nonfinite {key}')
            batches.append(record)
            age += 1
            for i in done.nonzero().flatten().tolist():
                episodes.append(dict(env_id=i, episode_id=int(episode[i]), length=int(age[i]),
                    terminated=bool(record['terminated'][i]), truncated=bool(record['truncated'][i]),
                    split=int(split[i])))
            episode += done.long()
            age[done.bool()] = 0
            if (step+1) % args.shard_steps == 0:
                flush()
    flush()
    (output / 'episodes.json').write_text(json.dumps(episodes))
    manifest.update(complete=True, completed_episodes=len(episodes),
        terminated_episodes=sum(e['terminated'] for e in episodes),
        censored_streams=int((age>0).sum()),
        peak_torch_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(f'COLLECT_OK {args.skill} samples={manifest["samples"]}', flush=True)
    env.close()
