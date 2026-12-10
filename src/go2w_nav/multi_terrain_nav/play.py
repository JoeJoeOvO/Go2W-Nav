"""Deterministic latent Planner playback with visible navigation goals."""
import argparse
import json
import time
from pathlib import Path


def main():
    from isaaclab.app import AppLauncher
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--navigation-version', type=int, choices=(1, 2), help='Explicit environment override for diagnostic replay')
    p.add_argument('--level', type=int, default=0)
    p.add_argument('--training-preview', action='store_true', help='Keep training curriculum and sample the Gaussian policy; no optimizer updates')
    p.add_argument('--video', action='store_true', help='Record 1280x720 MP4 with a top-right trajectory inset at 25 fps')
    p.add_argument('--route-preferred-levels', nargs=9, type=int, choices=range(6), help='Preferred levels by family for connected routes; transit tiles may differ')
    p.add_argument('--route-min-tiles', type=int, default=0, help='Extend coverage route with additional connected visits')
    p.add_argument('--family-levels', nargs=9, type=int, choices=range(6), help='Per-family levels in NINE_FAMILIES order; nine-robot playback only')
    p.add_argument('--seed', type=int, default=1042)
    p.add_argument('--focus', type=int, default=0, choices=range(9))
    p.add_argument('--tour', action='store_true', help='Switch terrain camera every 10 seconds')
    p.add_argument('--continuous-route', action='store_true', help='One robot follows a fixed adjacent-terrain route')
    p.add_argument('--all-terrains-route', action='store_true', help='Continuous route covering all nine terrain families with global map')
    p.add_argument('--route-families', nargs='+', default=['random_rough', 'hf_pyramid_slope', 'hf_pyramid_slope_inv', 'gap', 'boxes', 'low_pass', 'high_platform'], help='Terrain families allowed in coverage route, including intermediate tiles')
    p.add_argument('--show-occ', action='store_true', help='Overlay occupied input voxel centers for the followed robot')
    p.add_argument('--steps', type=int, default=0, help='0: run until window closes')
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    if args.video:
        args.enable_cameras = True
    if args.all_terrains_route:
        args.continuous_route = True
    if args.training_preview and args.continuous_route:
        p.error('Training preview uses the real goal sampler, not a scripted route')
    if args.family_levels and args.continuous_route:
        p.error('--family-levels requires nine-robot playback')
    if args.headless and args.steps == 0:
        p.error('Headless playback requires a finite --steps')
    args.output.mkdir(parents=True, exist_ok=False)
    app = AppLauncher(args)
    env = None
    video_writer = None
    try:
        import torch
        import numpy as np
        import isaaclab.sim as sim_utils
        from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
        from .environment import NavigationEnv
        from .config import PlannerConfig
        from .ppo import PlannerPPO
        from .terrains.nine_terrain import NINE_FAMILIES
        from .goals import GOAL_TYPES
        from go2w_nav.terrain_free_loco.autoencoder.model import ActionAutoencoder
        torch.set_num_threads(4)
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        settings = checkpoint['config'].copy()
        settings.setdefault('navigation_version', 1)
        if args.navigation_version is not None:
            settings['navigation_version'] = args.navigation_version
        settings.update(num_envs=1 if args.continuous_route else 9, total_envs=1 if args.continuous_route else 9, world_size=1, rank=0, env_offset=3 if args.continuous_route else 0,
                        seed=args.seed, initial_level=args.level, curriculum=settings.get('curriculum', True) if args.training_preview else False)
        if args.continuous_route:
            settings['continuous_episode_seconds'] = 3600. if args.all_terrains_route else 600.
            settings['single_robot_playback'] = True
        cfg = PlannerConfig(**settings)
        ae = checkpoint['autoencoder']
        state = ae['model']
        decoder = ActionAutoencoder(state['mean'], state['scale'], ae['latent_dim']).to(args.device)
        decoder.load_state_dict(state)
        decoder.eval().requires_grad_(False)
        env = NavigationEnv(cfg, decoder, ae, args.device)
        if args.family_levels:
            env.level[:] = torch.tensor(args.family_levels, device=args.device)[env.family]
            env.reset(env.ids)
            print('PLAYBACK_FAMILY_LEVELS', dict(zip(NINE_FAMILIES, args.family_levels)), flush=True)
        route_label = ''
        if args.continuous_route:
            if env.goal_sampler is None:
                raise ValueError('Continuous route requires navigation version 2')
            bank = env.goal_sampler
            route_rng = np.random.default_rng(args.seed + 777)
            route, targets = [], []
            def make_route():
                if args.all_terrains_route:
                    import heapq
                    allowed = {NINE_FAMILIES.index(name) for name in args.route_families} if args.route_families else set(range(9))
                    target_mask = sum(1 << f for f in allowed)
                    graph = bank.connections.cpu().numpy()
                    edge_cost = route_rng.uniform(.3, 5., graph.shape)
                    queue, best = [], {}
                    preferred = args.route_preferred_levels
                    starts = [(preferred[f] if preferred else args.level)*9+f for f in sorted(allowed)]
                    def covers_families(start):
                        seen, pending = {start}, [start]
                        while pending:
                            tile = pending.pop()
                            for nxt in np.flatnonzero(graph[tile]).tolist():
                                if nxt%9 in allowed and nxt not in seen:
                                    seen.add(nxt)
                                    pending.append(nxt)
                        return {t%9 for t in seen} == allowed
                    starts = [s for s in starts if covers_families(s)]
                    if not starts:
                        starts = [s for s in range(len(graph)) if s%9 in allowed and covers_families(s)]
                    if not starts:
                        raise RuntimeError('No connected component covers the requested terrain families')
                    # Pick a fresh starting family instead of always optimizing toward the same start.
                    if preferred:
                        starts = [int(route_rng.choice(starts))]
                    for start in starts:
                        state = (start, 1 << (start % 9))
                        initial_cost = float(route_rng.uniform(0, 15))
                        best[state] = initial_cost
                        heapq.heappush(queue, (initial_cost, start, state[1], [start]))
                    route = None
                    while queue:
                        cost, tile, mask, path = heapq.heappop(queue)
                        if cost != best[(tile, mask)]:
                            continue
                        if mask == target_mask:
                            route = path
                            break
                        for nxt in np.flatnonzero(graph[tile]).tolist():
                            if nxt % 9 not in allowed:
                                continue
                            newmask = mask | (1 << (nxt % 9))
                            difficulty_cost = (3 * abs(nxt//9-preferred[nxt%9]) if preferred else 2*(nxt//9))
                            newcost = cost + float(edge_cost[tile,nxt]) + difficulty_cost
                            key = (nxt, newmask)
                            if newcost < best.get(key, float('inf')):
                                best[key] = newcost
                                heapq.heappush(queue, (newcost, nxt, newmask, path+[nxt]))
                    if route is None:
                        raise RuntimeError('No connected route covers the allowed families without excluded terrain')
                    visits = np.bincount(route, minlength=len(graph))
                    while len(route) < args.route_min_tiles:
                        candidates = [n for n in np.flatnonzero(graph[route[-1]]).tolist() if n%9 in allowed]
                        forward = [n for n in candidates if len(route)<2 or n!=route[-2]]
                        candidates = forward or candidates
                        if not candidates:
                            break
                        cost = np.array([abs(n//9-preferred[n%9]) if preferred else n//9 for n in candidates])
                        weights = np.exp(-cost)/(1+visits[candidates])
                        nxt = int(route_rng.choice(candidates, p=weights/weights.sum()))
                        route.append(nxt)
                        visits[nxt] += 1
                else:
                    paths = [[args.level * 9 + family] for family in range(9)]
                    for _ in range(3):
                        expanded = [path+[n] for path in paths for n in bank.connections[path[-1]].nonzero().flatten().tolist()
                                    if n not in path and n % 9 not in [t % 9 for t in path]]
                        if not expanded:
                            break
                        paths = expanded
                    route = min(paths, key=lambda path: (max(t//9 for t in path), sum(t//9 for t in path)))
                targets = []
                for tile in (route if args.all_terrains_route else route[1:]):
                    valid = bank.valid[tile].clone()
                    candidates = valid.nonzero().flatten().cpu().numpy()
                    pick = int(route_rng.choice(candidates))
                    targets.append((tile, pick))
                return route, targets
            route, targets = make_route()
            route_state = {'index': 0}
            def route_goals(ids):
                j = min(route_state['index'], len(targets)-1)
                tile, pick = targets[j]
                env.goal[ids] = bank.positions[tile,pick]
                env.goal_tile[ids] = tile
                env.goal_kind[ids] = bank.kind[tile,pick]
                env.goal_support[ids] = bank.support[tile,pick]
                env.source_tile[ids] = bank.locate(env.robot.data.root_pos_w[ids])
            env._sample_goals = route_goals
            env.family[:] = route[0] % 9
            env.level[:] = route[0] // 9
            env.reset(env.ids)
            def save_route():
                nonlocal route_label
                route_label = ' -> '.join(f'{NINE_FAMILIES[t%9]} L{t//9}' for t in route)
                record = {'tiles':route,'route':route_label,
                          'goals':[bank.positions[t,p].tolist() for t,p in targets]}
                (args.output/'route.json').write_text(json.dumps(record,indent=2))
                with (args.output/'route_history.jsonl').open('a') as file:
                    file.write(json.dumps(record)+'\n')
                print('CONTINUOUS_ROUTE',route_label,flush=True)
            save_route()
        runner = PlannerPPO(env, args.output, ae, checkpoint['ae_sha256'])
        runner.configure_flow(checkpoint.get('flow'), checkpoint.get('flow_sha256'))
        runner.policy.load_state_dict(checkpoint['policy'])
        runner.policy.eval()
        occ_marker = None
        if args.show_occ:
            from .geometry import yaw_rotate
            occ_pos = env.robot.data.root_pos_w.clone()
            occ_quat = env.robot.data.root_quat_w.clone()
            grid_update = env.grid.update

            def capture_grid_pose(root_pos_w, root_quat_w, *values, **kwargs):
                result = grid_update(root_pos_w, root_quat_w, *values, **kwargs)
                ids = kwargs.get('env_ids')
                if ids is None:
                    occ_pos.copy_(root_pos_w)
                    occ_quat.copy_(root_quat_w)
                else:
                    occ_pos[ids] = root_pos_w
                    occ_quat[ids] = root_quat_w
                return result

            env.grid.update = capture_grid_pose
            occ_marker = VisualizationMarkers(VisualizationMarkersCfg(
                prim_path='/Visuals/PlannerOcc', markers={'occupied': sim_utils.SphereCfg(
                    radius=.025, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0., .85, 1.)))}))
            last_occ_key = None
            occ_status = ''
        # Visual-only geometry: no collider and no inclusion in the terrain raycast mesh.
        goal_marker = VisualizationMarkers(VisualizationMarkersCfg(prim_path='/Visuals/PlannerGoal', markers={
            'goal': sim_utils.SphereCfg(radius=.16, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.,1.,.1)))}))
        support_marker = VisualizationMarkers(VisualizationMarkersCfg(prim_path='/Visuals/GoalSupport', markers={
            'support': sim_utils.CylinderCfg(radius=.18, height=.02, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.,.8,0.)))}))
        height_marker = VisualizationMarkers(VisualizationMarkersCfg(prim_path='/Visuals/GoalHeight', markers={
            'line': sim_utils.CuboidCfg(size=(1.,1.,1.), visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.,.8,0.)))}))
        trajectory = None
        boundary_marker = None
        if args.training_preview and env.goal_tasks is not None:
            boundary_marker = VisualizationMarkers(VisualizationMarkersCfg(prim_path='/Visuals/TaskBoundary', markers={
                'edge': sim_utils.CuboidCfg(size=(1.,1.,1.), visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.,.45,.05)))}))
        if args.all_terrains_route and (not args.headless or args.video):
            from .trajectory_view import TrajectoryView
            trajectory = TrajectoryView(env, args.output, route, show_window=not args.headless)
        if args.video:
            import omni.replicator.core as rep
            import imageio.v2 as imageio
            from PIL import Image, ImageDraw
            video_product = rep.create.render_product(env.env.cfg.viewer.cam_prim_path, (1280, 720))
            video_rgb = rep.AnnotatorRegistry.get_annotator('rgb')
            video_rgb.attach([video_product])
            video_writer = imageio.get_writer(str(args.output/'replay.mp4'), fps=25, codec='libx264', quality=8)
        label = None
        occ_image = None
        if not args.headless:
            import omni.ui as ui
            # The environment panel contains Simulation Settings and overlaps playback.
            if env.env._window is not None:
                env.env._window.ui_window.visible = False
            window = ui.Window('Planner playback', width=360, height=420)
            with window.frame:
                label = ui.Label('', word_wrap=True, alignment=ui.Alignment.LEFT_TOP)
            if args.show_occ:
                from omni.kit.viewport.utility import create_viewport_window
                from pxr import UsdGeom, Gf, Sdf
                import itertools
                # Separate display geometry, far above the physics scene; no colliders.
                occ_offset = torch.tensor([0., 0., 1000.], device=env.device)
                occ_image = VisualizationMarkers(VisualizationMarkersCfg(
                    prim_path='/Visuals/OccPanel/Voxels', markers={'occupied': sim_utils.CuboidCfg(
                        size=(.075, .075, .075), visual_material=sim_utils.PreviewSurfaceCfg(
                            diffuse_color=(0., .85, 1.)))}))
                stage = env.env.sim.stage
                low, high = env.grid.grid.minimum, env.grid.grid.maximum
                corners = list(itertools.product(*zip(low, high)))
                edges = [(a,b) for i,a in enumerate(corners) for b in corners[i+1:]
                         if sum(x != y for x,y in zip(a,b)) == 1]
                def lines(path, segments, color, width):
                    curve = UsdGeom.BasisCurves.Define(stage, path)
                    curve.CreateTypeAttr('linear')
                    curve.CreateCurveVertexCountsAttr([2]*len(segments))
                    curve.CreatePointsAttr([Gf.Vec3f(x,y,z+1000.) for seg in segments for x,y,z in seg])
                    curve.CreateWidthsAttr([width])
                    curve.SetWidthsInterpolation('constant')
                    curve.CreateDisplayColorAttr([Gf.Vec3f(*color)])
                lines('/Visuals/OccPanel/Bounds', edges, (1.,1.,1.), .018)
                lines('/Visuals/OccPanel/Forward', [((0,0,0),(.6,0,0)),((.6,0,0),(.45,.1,0)),((.6,0,0),(.45,-.1,0))], (1.,.15,.15), .035)
                lines('/Visuals/OccPanel/Left', [((0,0,0),(0,.5,0))], (.2,1.,.2), .025)
                lines('/Visuals/OccPanel/Up', [((0,0,0),(0,0,.5))], (.3,.4,1.), .025)
                camera_path = '/Visuals/OccPanel/Camera'
                camera = UsdGeom.Camera.Define(stage, camera_path)
                camera.CreateClippingRangeAttr(Gf.Vec2f(.1, 50.))
                occ_window = create_viewport_window('Lidar Occ 3D', width=520, height=480,
                                                    camera_path=Sdf.Path(camera_path))
                occ_window.viewport_api.set_texture_resolution((640, 480))
                env.env.sim.set_camera_view((7.,-8.,1006.), (1.2,0.,1000.1), camera_path)
                print('OCC_3D_READY: bounds X[-1.2,3.6] Y[-1.6,1.6] Z[-0.8,1.0]', flush=True)

                def update_occ_image(index):
                    cells = env.occ[index, 0].nonzero()
                    local = (cells[:, [2,1,0]].float()+.5)*env.grid.grid.resolution
                    local += local.new_tensor(env.grid.grid.minimum)
                    occ_image.set_visibility(len(cells)>0)
                    if len(cells):
                        occ_image.visualize(translations=local+occ_offset)
        meta = dict(checkpoint=str(args.checkpoint.resolve()), iteration=checkpoint['iteration'],
                    samples=checkpoint['samples'], level=args.level, seed=args.seed,
                    navigation_version=cfg.navigation_version, ae_sha256=checkpoint['ae_sha256'], actuator_types={k:type(v).__name__ for k,v in env.robot.actuators.items()},
                    goal_marker='green sphere: base-height target')
        (args.output/'playback.json').write_text(json.dumps(meta,indent=2))
        docked = False
        step = 0
        goal_numbers = [1] * cfg.num_envs
        reset_counts = [0] * cfg.num_envs
        last_events = ['Initial safe spawn'] * cfg.num_envs
        with (args.output/'episodes.jsonl').open('a') as episodes, torch.no_grad():
            while app.app.is_running() and (args.steps == 0 or step < args.steps):
                tick = time.monotonic()
                if not args.headless and not docked and step >= 10:
                    if env.env._window is not None:
                        env.env._window.ui_window.visible = False
                    for settings_title in ('Simulation Settings', 'Simulation settings'):
                        settings_window = ui.Workspace.get_window(settings_title)
                        if settings_window:
                            settings_window.visible = False
                    viewport = next((w for w in ui.Workspace.get_windows()
                                     if w.title.startswith('Viewport')), None)
                    if viewport:
                        window.dock_in(viewport, ui.DockPosition.RIGHT, 0.25)
                        window.focus()
                        if trajectory is not None:
                            trajectory.dock(window)
                        if occ_image is not None:
                            ui.Workspace.get_window('Lidar Occ 3D').dock_in(window, ui.DockPosition.BOTTOM, 0.62)
                            print('OCC_WINDOW_DOCKED', flush=True)
                        docked = True
                        print('PLAYBACK_DOCKED_RIGHT', viewport.title, flush=True)

                if trajectory is not None and trajectory.reset_requested:
                    trajectory.reset_requested = False
                    route, targets = make_route()
                    route_state['index'] = 0
                    env.family[:] = route[0] % 9
                    env.level[:] = route[0] // 9
                    save_route()
                    env.reset(env.ids)
                    trajectory.reset(env.robot.data.root_pos_w[0].detach().cpu().numpy())
                    trajectory.draw(env.robot.data.root_pos_w[0].detach().cpu().numpy(),
                                    env.goal[0].detach().cpu().numpy())
                    reset_counts[0] += 1
                    goal_numbers[0] = 1
                    last_events[0] = 'MANUAL RESET: new randomized route'
                    print('MANUAL_RESET_OK', flush=True)
                previous_goal = env.goal[0].detach().cpu().numpy().copy() if trajectory is not None else None
                dist, _ = runner.prediction(env.observe())
                _, _, _, done, info, success = env.step(runner.map_latent(dist.sample() if args.training_preview else dist.mean))
                for row in info:
                    episodes.write(json.dumps(row)+'\n')
                    i = row['env']
                    reason = 'SUCCESS' if row['success'] else ('FAILURE' if row['failure'] else 'TIMEOUT')
                    reset = bool(done[i])
                    action = 'RESET TO SPAWN' if reset else 'NEXT GOAL (NO RESET)'
                    last_events[i] = f'{reason}: {action} at {step*env.dt:.1f}s'
                    goal_numbers[i] += 1
                    reset_counts[i] += int(reset)
                    print(f'NAV_EVENT env={i} {last_events[i]}', flush=True)
                if info:
                    episodes.flush()
                if trajectory is not None:
                    trajectory.record(env.robot.data.root_pos_w[0].detach().cpu().numpy(), previous_goal, info, bool(done[0]), step)
                if args.continuous_route:
                    if bool(done[0]):
                        route, targets = make_route()
                        route_state['index'] = 0
                        env.family[:] = route[0] % 9
                        env.level[:] = route[0] // 9
                        save_route()
                    elif bool(success[0]):
                        route_state['index'] += 1
                        if route_state['index'] >= len(targets):
                            print('CONTINUOUS_ROUTE_COMPLETE', flush=True)
                            break
                        route_goals(env.ids)
                env.finish_episodes(done, success)
                if trajectory is not None and bool(done[0]):
                    trajectory.reset(env.robot.data.root_pos_w[0].detach().cpu().numpy())
                if trajectory is not None and step % 5 == 0:
                    trajectory.draw(env.robot.data.root_pos_w[0].detach().cpu().numpy(), env.goal[0].detach().cpu().numpy())
                goal_marker.visualize(translations=env.goal)
                if env.goal_sampler is not None:
                    ground = env.goal.clone()
                    ground[:,2] = env.goal_support + .015
                    support_marker.visualize(translations=ground)
                    middle = (ground+env.goal)*.5
                    line_scale = torch.full_like(middle,.025)
                    line_scale[:,2] = (env.goal[:,2]-ground[:,2]).abs().clamp_min(.01)
                    height_marker.visualize(translations=middle,scales=line_scale)
                else:
                    support_marker.set_visibility(False)
                    height_marker.set_visibility(False)
                if boundary_marker is not None:
                    centers = env.goal_sampler.centers[env.goal_tasks.anchor].cpu().numpy()
                    lines, scales = [], []
                    for i, c in enumerate(centers):
                        family = int(env.family[i])
                        if int(env.goal_tasks.stage[i]) >= 3 and not (family>=6 and int(env.goal_tasks.phase[i])<2):
                            continue
                        width = ({6:1.5,7:1.35,8:.8}.get(family,7.5))
                        z = float(env.terrain.env_origins[i,2])+.06
                        for dx in (-7.5,7.5):
                            lines.append([c[0]+dx,c[1],z]);scales.append([.04,width*2,.04])
                        for dy in (-width,width):
                            lines.append([c[0],c[1]+dy,z]);scales.append([15.,.04,.04])
                    boundary_marker.set_visibility(bool(lines))
                    if lines:
                        boundary_marker.visualize(translations=np.array(lines),scales=np.array(scales))
                index = 0 if args.continuous_route else ((args.focus + step // 500) % 9 if args.tour else args.focus)
                if occ_marker is not None:
                    occ_key = (index, int(env.scan_version[index]))
                    if occ_key != last_occ_key:
                        cells = env.occ[index, 0].nonzero()
                        local = (cells[:, [2, 1, 0]].float() + .5) * env.grid.grid.resolution
                        local += local.new_tensor(env.grid.grid.minimum)
                        world = yaw_rotate(local, occ_quat[index]) + occ_pos[index]
                        occ_marker.set_visibility(len(cells) > 0)
                        if len(cells):
                            occ_marker.visualize(translations=world)
                        occ_status = (f'\nOcc: cyan = occupied voxel centers (10 cm grid)\n'
                                      f'Occupied: {len(cells)} | Known-now: {int(env.occ[index, 1].sum())}\n'
                                      'Known-now channel is counted, not rendered.')
                        last_occ_key = occ_key
                        if occ_image is not None:
                            update_occ_image(index)
                pos = env.robot.data.root_pos_w[index].cpu().numpy()
                goal = env.goal[index].cpu().numpy()
                # Track the robot every control frame, independently of goal distance.
                # A fixed world orientation avoids abrupt camera spins during turns.
                center = pos + np.array([0., 0., .25])
                if not args.headless or args.video:
                    env.env.sim.set_camera_view(
                        (center + np.array([3., -4., 2.5])).tolist(), center.tolist())
                if args.video and step % 2 == 0:
                    env.env.sim.render()
                    pixels = video_rgb.get_data()
                    if pixels.size == 0:
                        raise RuntimeError('Video renderer returned an empty frame')
                    frame = Image.fromarray(pixels[:, :, :3]).convert('RGB')
                    if trajectory is not None:
                        trajectory.draw(pos, goal)
                        inset = trajectory.image.convert('RGB').resize((288,288))
                        frame.paste(inset, (976,16))
                        ImageDraw.Draw(frame).rectangle((975,15,1264,304), outline='white', width=2)
                    video_writer.append_data(np.asarray(frame))
                if step % 5 == 0:
                    if label:
                        target = (f'{NINE_FAMILIES[int(env.goal_tile[index])%9]} / level {int(env.goal_tile[index])//9} / '
                                  f'{GOAL_TYPES[int(env.goal_kind[index])]}' if cfg.navigation_version == 2 else 'legacy target')
                        label.text = (f'Latent {ae["latent_dim"]}D | Policy {checkpoint["iteration"]} | Task v{cfg.navigation_version} | Spawn: {NINE_FAMILIES[int(env.family[index])]} L{int(env.level[index])}\n'
                                      f'Goal #{goal_numbers[index]}: {target}\n'
                                      f'XYZ: {goal[0]:.2f}, {goal[1]:.2f}, {goal[2]:.2f} | 3D distance: {np.linalg.norm(goal-pos):.2f} m\n'
                                      f'Goal timer: {int(env.segment_steps[index])*env.dt:.1f}/{cfg.goal_timeout_seconds:.0f}s | '
                                      f'Episode: {int(env.steps[index])*env.dt:.1f}/{cfg.continuous_episode_seconds:.0f}s\n'
                                      f'Resets: {reset_counts[index]} | {last_events[index]}\n'
                                      + (f'Navigation stage: {int(env.goal_tasks.stage[index])} | Task phase: {int(env.goal_tasks.phase[index])}\n' if env.goal_tasks is not None else '')
                                      + ('Training preview: Gaussian sampling, no updates. Orange: allowed region.\n' if args.training_preview else '')
                                      + 'Green sphere: body-height target.\n'
                                      'Camera follows this robot; distant goals may be outside the view.'
                                      + (occ_status if occ_marker is not None else '')
                                      + ('\nRoute: '+route_label if args.continuous_route else ''))
                step += 1
                if not args.headless:
                    time.sleep(max(0.,env.dt-(time.monotonic()-tick)))
        (args.output/'completed.json').write_text(json.dumps({'steps':step,'goals':env.goal.cpu().tolist()}))
        print('PLAY_PLANNER_OK',step,flush=True)
    except Exception:
        import traceback, os, sys
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    finally:
        if video_writer is not None:
            video_writer.close()
        if env is not None:
            env.close()
        app.app.close()


if __name__ == '__main__':
    main()
