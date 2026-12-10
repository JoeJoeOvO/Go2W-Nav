from dataclasses import dataclass


@dataclass
class PlannerConfig:
    single_robot_playback: bool = False
    # Old checkpoints explicitly select version 1 when loaded.
    navigation_version: int = 2
    goal_timeout_seconds: float = 30.0
    continuous_episode_seconds: float = 120.0
    cross_terrain_probability: float = 0.25
    goal_min_distance: float = 1.0
    goal_max_distance: float = 28.0
    goal_height_tolerance: float = 0.15
    tilt_limit_degrees: float = 35.0
    tilt_weight: float = 0.5
    angular_velocity_weight: float = 0.01
    joint_limit_weight: float = 1.0
    joint_acceleration_weight: float = 1e-7
    hip_deviation_weight: float = 0.1
    undesired_contact_weight: float = 0.5
    num_envs: int = 36
    seed: int = 42
    total_envs: int = 0
    world_size: int = 1
    rank: int = 0
    env_offset: int = 0
    minibatches: int = 32
    target_kl: float = 0.03
    sensor_batch_size: int = 512
    initial_level: int = 0
    curriculum: bool = True
    episode_seconds: float = 30.0
    success_radius: float = 0.5
    success_hold_seconds: float = 0.2
    progress_weight: float = 0.5
    success_bonus: float = 20.0
    failure_penalty: float = 5.0
    time_cost_per_second: float = 0.2
    smoothness_weight: float = 0.002
    load_weight: float = 0.01
    collision_weight: float = 0.2
    horizon: int = 24
    epochs: int = 4
    batch_size: int = 128
    learning_rate: float = 3e-4
    gamma: float = 0.998
    gae_lambda: float = 0.97
    clip: float = 0.2
    entropy_weight: float = 0.001
    max_grad_norm: float = 1.0
    action_mapping: str = "direct"
    flow_path: str = ""
    conditional_flow: bool = False
    flow_bound: float = 0.0  # 0: legacy unbounded; >0: bound*tanh(raw/bound)
    flow_activation: str = "tanh"
    flow_gaussian_scale: float = 1.0
    latent_support_weight: float = 0.0
    latent_support_path: str = ""

    def validate(self):
        if self.conditional_flow and self.action_mapping != "flow":
            raise ValueError("Conditional Flow requires flow mapping")
        if self.flow_activation not in ("tanh", "gaussian_weighted"):
            raise ValueError("Unknown Flow activation")
        if not 0 < self.flow_gaussian_scale < float("inf"):
            raise ValueError("Gaussian scale must be finite and positive")
        if self.flow_activation == "gaussian_weighted" and (self.action_mapping != "flow" or self.flow_bound <= 0):
            raise ValueError("Gaussian activation requires bounded Flow mapping")
        if not 0 <= self.flow_bound < float("inf"):
            raise ValueError("flow_bound must be finite and nonnegative")
        if self.action_mapping not in ("direct", "flow"):
            raise ValueError("Unknown action mapping")
        if self.action_mapping == "flow" and self.latent_support_weight != 0:
            raise ValueError("Flow experiment requires support loss disabled")
        if not 0 <= self.latent_support_weight < float("inf"):
            raise ValueError("latent_support_weight must be finite and nonnegative")
        if self.navigation_version not in (1, 2):
            raise ValueError('Unsupported navigation version')
        if not 0 <= self.cross_terrain_probability <= 1:
            raise ValueError('cross_terrain_probability must be in [0, 1]')
        if not 0 < self.goal_min_distance < self.goal_max_distance:
            raise ValueError('Invalid goal distance range')
        if min(self.goal_timeout_seconds, self.continuous_episode_seconds, self.goal_height_tolerance) <= 0:
            raise ValueError('Goal and episode limits must be positive')
        if not 0 < self.tilt_limit_degrees < 90:
            raise ValueError('Invalid tilt tolerance')
        if min(self.tilt_weight, self.angular_velocity_weight, self.joint_limit_weight,
               self.joint_acceleration_weight, self.hip_deviation_weight, self.undesired_contact_weight) < 0:
            raise ValueError('Regularization weights must be nonnegative')
        if self.single_robot_playback and (self.num_envs != 1 or self.world_size != 1 or self.curriculum):
            raise ValueError('Single robot playback requires one environment, one device and no curriculum')
        if self.num_envs < 9 and not self.single_robot_playback:
            raise ValueError('Each rank needs at least nine environments')
        if not 0 <= self.initial_level <= 5:
            raise ValueError('initial_level must be 0..5')
        if min(self.horizon, self.epochs, self.batch_size, self.episode_seconds, self.minibatches, self.sensor_batch_size) <= 0:
            raise ValueError('Training sizes and episode duration must be positive')
