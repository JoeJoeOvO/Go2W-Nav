"""Frozen-expert collection. Import simulator-dependent code after AppLauncher."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from .spatial_selection import climb_window, inside_window, jump_window

TASKS = {k: f"Go2W-Nav-{k.title()}-v0" for k in ("gait", "climb", "jump")}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def collect(args):
    torch.set_num_threads(4)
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
    climb_bounds = None
    if args.skill == 'climb':
        from .climb_config import climb_collection_config, CLIMB_MARGIN_M
        cfg, agent, climb_bounds = climb_collection_config(args.num_envs, args.device, args.seed)
    elif args.skill == 'jump':
        from .jump_config import jump_collection_config
        cfg, agent = jump_collection_config(args.num_envs, args.device, args.seed)
    else:
        from .gait_config import gait_collection_config
        cfg, agent = gait_collection_config(args.num_envs, args.device, args.seed, max_episode_steps=3000 if getattr(args,'gait_grid',False) else 600)
        if getattr(args,'gait_grid',False):
            from .gait_grid import ROLLING_YAW_LIMIT
            cfg.commands.base_velocity.resampling_time_range=(1e9,1e9)
            cfg.commands.base_velocity.rolling_yaw_rate_limit=ROLLING_YAW_LIMIT
    if getattr(args, 'gait_approach', False):
        from .skill_handoff import handoff_config
        cfg, agent, handoff_line = handoff_config(args.skill, args.num_envs, args.device, args.seed)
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
        if args.trajectories:
            from .trajectory_rules import jump_success, no_reference_failure
            cfg.terminations.task_succeeded.func = jump_success
            cfg.terminations.task_failed.func = no_reference_failure
    # Bound allocations for this small local collection batch; physics parameters unchanged.
    if args.num_envs <= 64:
        cfg.sim.physx.gpu_max_rigid_contact_count = 2**20
        cfg.sim.physx.gpu_max_rigid_patch_count = 2**17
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
    if args.skill == 'gait':
        manifest['command_sampling'] = 'Sample on reset and every 300 control steps; heading control disabled; rolling yaw limit +/-0.5rad/s'
        manifest['max_episode_steps'] = 600
        manifest['command_interval_steps'] = 300
    if climb_bounds is not None:
        manifest['spatial_selection'] = dict(
            coordinate='pre-action root_position.x relative to scene.env_origins',
            bounds_m=list(climb_bounds), margin_m=CLIMB_MARGIN_M, inclusive=True,
            max_episode_steps=600, start_offset_m=-1.0,
            note='Every control step inside window; no samples outside; not a success filter')
    if args.skill == 'jump':
        manifest['jump_reset_note'] = 'Play-style gray plane; ground starts only; continuous random goals; reference-line trigger; no locomotion-only slots'
        manifest['jump_target_ranges'] = dict(height=cfg.commands.parkour.continuous_target_height_range,
            x=cfg.commands.parkour.continuous_target_x_range, y=cfg.commands.parkour.continuous_target_y_range)
        manifest['spatial_selection'] = dict(coordinate='pre-action root_position.x relative to scene.env_origins',
            start='takeoff reference line - 0.2m', end='commanded target x + 0.2m',
            margin_m=0.2, inclusive=True, note='Position filter only; not measured touchdown or success')
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    if getattr(args,'gait_grid',False):
        from .grid_collection import collect_grid
        collect_grid(args,env,policy,manifest,output)
        return
    if args.trajectories:
        from .trajectory_collection import collect_trajectories
        handoff = None
        if getattr(args, 'gait_approach', False):
            from .skill_handoff import SkillHandoff, gait_observations
            gs = torch.load(args.gait_checkpoint, map_location='cpu', weights_only=False)
            if gs['task'] != TASKS['gait'] or gs['cfg'].get('clip_actions') != clip:
                raise ValueError('Gait checkpoint task/clipping mismatch')
            pc = dict(gs['cfg']['policy']); pc.pop('class_name')
            gp = ActorCritic(gait_observations(obs), gs['cfg']['obs_groups'], env.num_actions, **pc).to(args.device)
            gp.load_state_dict(gs['model_state_dict'], strict=True)
            gp.eval().requires_grad_(False)
            handoff = SkillHandoff(env, args.skill, handoff_line, gp, policy)
            manifest['handoff'] = dict(root_x_line=handoff_line, approach_gait='rolling/trot/bound, balanced attempts', body_height_range=list(cfg.commands.gait_velocity.body_height),
                gait_checkpoint=str(args.gait_checkpoint), gait_checkpoint_sha256=sha256(args.gait_checkpoint),
                record_start_x=handoff_line-.6, controller_id={'0':'approach_gait','1':args.skill,'2':'departure_gait'},
                departure='climb: back+0.3m and grounded upright; jump: airborne then grounded upright; independent uniform gait and height; record departure for 0.5s then terminate',
                note='Continuous same-episode actions; preserve crossing windows for conditional Flow')
            manifest['spatial_selection'].update(start=handoff_line-.6,
                note='Retain 0.6m before takeover, followed by specialist segment; episode_step identifies any gaps')
            if climb_bounds is not None:
                manifest['spatial_selection']['bounds_m'] = [handoff_line-.6, climb_bounds[1]]
        collect_trajectories(args, env, policy, manifest, output, climb_bounds, handoff=handoff)
        return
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
            jump_selected = None
            if args.skill == 'jump':
                record['target_descriptor'] = cpu(command.target_descriptor)
                jump_selected = inside_window(record['root_position'][:, 0],
                    jump_window(command.cfg.front_leg_takeoff_line_x, record['target_descriptor'][:, 1]))
            obs, reward, done, extra = env.step(actions)
            record['reward'] = cpu(reward)
            record['terminated'] = cpu(base.termination_manager.terminated)
            record['truncated'] = cpu(base.termination_manager.time_outs)
            for key, array in record.items():
                if np.issubdtype(array.dtype, np.floating) and not np.isfinite(array).all():
                    raise ValueError(f'Nonfinite {key}')
            # Select using the PRE-step position: env.step may already reset a
            # terminated robot or move its environment origin via curriculum.
            selected = (inside_window(record['root_position'][:, 0], climb_bounds)
                        if climb_bounds is not None else np.ones(env.num_envs, dtype=bool))
            if jump_selected is not None:
                selected = jump_selected
            if selected.any():
                batches.append({key: array[selected] for key, array in record.items()})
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
