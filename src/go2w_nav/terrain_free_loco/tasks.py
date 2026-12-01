"""Only the three supported skills and Climb's prerequisite task are registered."""

import importlib
import gymnasium as gym

_ROOT = "go2w_nav.terrain_free_loco.skills"
TASKS = {
    "Go2W-Nav-Gait-v0": (
        "gait.envs.gait_pose_env_cfg",
        "Go2WGaitPose",
        "gait.rsl_rl_ppo_cfg",
        "Go2WGaitPoseMLPPPORunnerCfg",
    ),
    "Go2W-Nav-Climb-Pretrain-v0": (
        "climb.envs.rough_env_cfg",
        "Go2WRough",
        "climb.rsl_rl_ppo_cfg",
        "Go2WRoughMLPPPORunnerCfg",
    ),
    "Go2W-Nav-Climb-v0": (
        "climb.envs.high_platform_env_cfg",
        "Go2WHighPlatform",
        "climb.rsl_rl_ppo_cfg",
        "Go2WHighPlatformMLPPPORunnerCfg",
    ),
    "Go2W-Nav-Jump-v0": (
        "jump.envs.parkour_goal_grid_env_cfg",
        "Go2WParkourGoalGrid",
        "jump.rsl_rl_ppo_cfg",
        "Go2WParkourGoalGridMLPPPORunnerCfg",
    ),
}
for task, (module, name, agent_module, agent_name) in TASKS.items():
    gym.register(
        id=task,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{_ROOT}.{module}:{name}EnvCfg",
            "play_env_cfg_entry_point": f"{_ROOT}.{module}:{name}PlayEnvCfg",
            "rsl_rl_cfg_entry_point": f"{_ROOT}.{agent_module}:{agent_name}",
        },
    )


def configs(task, play=False):
    module, name, agent_module, agent_name = TASKS[task]
    env_type = getattr(importlib.import_module(f"{_ROOT}.{module}"), name + ("PlayEnvCfg" if play else "EnvCfg"))
    agent_type = getattr(importlib.import_module(f"{_ROOT}.{agent_module}"), agent_name)
    agent = agent_type()
    agent.experiment_name = task.removeprefix("Go2W-Nav-").removesuffix("-v0").lower()
    agent.resume_experiment_name = None
    agent.logger = "tensorboard"
    return env_type(), agent
