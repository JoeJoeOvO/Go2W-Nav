"""Inspect the local USD and action terms in Isaac Lab. No hardware or simulation steps."""
from isaaclab.app import AppLauncher

launcher = AppLauncher(headless=True, device="cpu")
app = launcher.app
try:
    from types import SimpleNamespace
    from contract import NAMES, SDK_INDEX, Q0
    import torch
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedEnvCfg
    from go2w_nav.terrain_free_loco.skills.gait.envs.flat_env_cfg import Go2WActionsCfg, Go2WSceneCfg
    from go2w_nav.planner.skill_interface.executor import FrozenSkills
    from go2w_nav.common.skill_components.robot import GO2W_SDK_JOINT_NAMES

    scene = Go2WSceneCfg(num_envs=1, env_spacing=2.0)
    scene.height_scanner = None
    scene.terrain.visual_material = None
    cfg = ManagerBasedEnvCfg(scene=scene, actions=Go2WActionsCfg(), observations=SimpleNamespace(), decimation=4)
    cfg.sim.device, cfg.sim.dt, cfg.sim.render_interval = "cpu", .005, 4
    env = ManagerBasedEnv(cfg)
    try:
        skills = FrozenSkills(env)
        robot = skills.robot
        names = [robot.joint_names[i] for i in skills.joints]
        indices = [GO2W_SDK_JOINT_NAMES.index(n) for n in names]
        print("ASSET", names, "SDK indices", indices, flush=True)
        print("ASSET q0", robot.data.default_joint_pos.tolist(), flush=True)
        if names != NAMES or indices != SDK_INDEX:
            raise ValueError("Go2W order changed")
        torch.testing.assert_close(robot.data.default_joint_pos, Q0, rtol=0, atol=0)
        probe = torch.arange(16, dtype=torch.float32).reshape(1, 16) / 16
        for key, part, expected in (
            ("joint_pos", probe[:, :12], robot.data.default_joint_pos[:, skills.legs] + .25 * probe[:, :12]),
            ("joint_vel", probe[:, 12:], 10 * probe[:, 12:]),
        ):
            term = env.action_manager.get_term(key)
            term.process_actions(part)
            torch.testing.assert_close(term.processed_actions, expected, rtol=0, atol=0)
            print("ASSET", key, term._joint_names, "scale + offset OK", flush=True)
    finally:
        env.close()
finally:
    app.close()
