from dataclasses import dataclass


@dataclass
class PlannerConfig:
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
    horizon: int = 128
    epochs: int = 4
    batch_size: int = 128
    learning_rate: float = 3e-4
    gamma: float = 0.998
    gae_lambda: float = 0.97
    clip: float = 0.2
    entropy_weight: float = 0.001
    max_grad_norm: float = 1.0

    def validate(self):
        if self.num_envs < 9:
            raise ValueError('Each rank needs at least nine environments')
        if not 0 <= self.initial_level <= 5:
            raise ValueError('initial_level must be 0..5')
        if min(self.horizon, self.epochs, self.batch_size, self.episode_seconds, self.minibatches, self.sensor_batch_size) <= 0:
            raise ValueError('Training sizes and episode duration must be positive')
