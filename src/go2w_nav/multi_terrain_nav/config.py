from dataclasses import dataclass


ROUGH_FAMILIES = ('pyramid_stairs','pyramid_stairs_inv','boxes','random_rough','hf_pyramid_slope','hf_pyramid_slope_inv')
NINE_FAMILIES = ROUGH_FAMILIES + ('gap','low_pass','high_platform')
SIDE_FAMILIES = NINE_FAMILIES[-3:]


PRIOR_PATH = "outputs/sota_model/conditional_flow/best.pt"

# Only fresh single-terrain runs opt in. Older checkpoints and the mixed
# control keep their original rewards and time-limit semantics.
COURSE_DEFAULTS = dict(
    forward_goal_curriculum=True,
    progress_weight=2., success_bonus=10., failure_penalty=10., time_cost_per_second=.1,
    smoothness_weight=.01, second_difference_weight=.005, load_weight=.05, collision_weight=1.,
    tilt_weight=.5, angular_velocity_weight=.01, joint_acceleration_weight=1e-6,
    hip_deviation_weight=0., undesired_contact_weight=.5,
    stagnation_seconds=10., goal_timeout_penalty=5., success_hold_seconds=.10,
)


def training_settings(settings, terrain):
    """Resolve fresh-run defaults. Never apply fresh-run defaults to a checkpoint."""
    settings = settings.copy()
    if terrain is not None:
        if 'terrain' in settings and settings['terrain'] != terrain:
            raise ValueError('CLI and config disagree about terrain')
        settings['terrain'] = terrain
    if 'terrain' not in settings:
        raise ValueError('Select --terrain explicitly (use mixed for continuous navigation)')
    if settings['terrain'] == 'mixed':
        settings['terrain'] = None
    if settings['terrain'] is not None:
        settings.setdefault('cross_terrain_probability', 0.)
        for key, value in COURSE_DEFAULTS.items():
            settings.setdefault(key, value)
    if settings.setdefault('action_mapping', 'flow') == 'flow':
        settings.setdefault('conditional_flow', True)
        settings.setdefault('state_dependent_std', True)
        settings.setdefault('flow_path', PRIOR_PATH)
    if settings.get('split', 'train') != 'train':
        raise ValueError('Held-out tasks are evaluation only')
    return settings


@dataclass
class PlannerConfig:
    terrain: str | None = None
    split: str = 'train'
    single_robot_playback: bool = False
    # Old checkpoints explicitly select version 1 when loaded.
    navigation_version: int = 2
    forward_goal_curriculum: bool = False  # Older checkpoints used random spawn yaw.
    goal_timeout_seconds: float = 30.0
    goal_timeout_penalty: float | None = None  # Legacy isolated tasks truncate on missed goals.
    stagnation_seconds: float = 0.0  # Zero disables the progress timer.
    stagnation_progress: float = 0.15
    stagnation_penalty: float = 5.0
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
    pointcloud_dr: bool = False
    vision_delay_min_steps: int = -1  # -1: auto (1..2 when pointcloud_dr=True, else 0..0)
    vision_delay_max_steps: int = -1
    initial_level: int = 0
    initial_course: int = 0
    distance_curriculum: bool = True
    curriculum: bool = True
    episode_seconds: float = 30.0
    success_radius: float = 0.5
    success_hold_seconds: float = 0.2
    progress_weight: float = 0.5
    success_bonus: float = 20.0
    failure_penalty: float = 5.0
    time_cost_per_second: float = 0.2
    smoothness_weight: float = 0.002
    second_difference_weight: float = 0.0  # Missing in older checkpoints.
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
    state_dependent_std: bool = False  # Legacy checkpoint configs omit this field.
    flow_bound: float = 0.0  # 0: unbounded; >0: bound*tanh(raw/bound)
    flow_activation: str = "tanh"
    flow_gaussian_scale: float = 1.0
    latent_support_weight: float = 0.0
    latent_support_path: str = ""

    @property
    def map_seed(self):
        # Use independent geometry even when comparing splits with the same CLI seed.
        if self.terrain is None:
            return self.seed
        return (self.seed + {'train': 0, 'validation': 1_000_000_007, 'test': 2_000_000_033}[self.split]) % 2**32

    def validate(self):
        if not isinstance(self.forward_goal_curriculum, bool) or (self.forward_goal_curriculum and self.terrain is None):
            raise ValueError('Forward goal curriculum requires a boolean and an isolated terrain when enabled')
        if self.split not in ('train', 'validation', 'test'):
            raise ValueError('Unknown scene split')
        if self.split != 'train' and self.curriculum:
            raise ValueError('Held-out levels must stay fixed')
        if self.terrain is not None:
            if self.terrain not in NINE_FAMILIES or self.navigation_version != 2 or self.cross_terrain_probability:
                raise ValueError('An isolated course requires a known family, v2 and zero cross-terrain probability')
        elif self.stagnation_seconds or self.goal_timeout_penalty is not None:
            raise ValueError('Stagnation and goal timeout penalties require an isolated course')
        if self.stagnation_seconds != 0 and not .02 <= self.stagnation_seconds < float('inf'):
            raise ValueError('Stagnation time must be zero or at least one control step')
        if not 0 < self.stagnation_progress < float('inf'):
            raise ValueError('Stagnation progress must be finite and positive')
        if not 0 <= self.stagnation_penalty < float('inf') or (
                self.goal_timeout_penalty is not None and not 0 <= self.goal_timeout_penalty < float('inf')):
            raise ValueError('Task penalties must be finite and nonnegative')
        if self.num_envs < 1 or self.success_hold_seconds < .02 or self.success_radius <= 0:
            raise ValueError('Invalid environment count or arrival tolerance')
        if self.conditional_flow != (self.action_mapping == "flow"):
            raise ValueError("Only conditional Flow and direct latent mappings are supported")
        if not isinstance(self.state_dependent_std, bool):
            raise ValueError("state_dependent_std must be a boolean")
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
        weights = (self.smoothness_weight, self.second_difference_weight, self.load_weight,
                   self.collision_weight, self.tilt_weight, self.angular_velocity_weight,
                   self.joint_limit_weight, self.joint_acceleration_weight,
                   self.hip_deviation_weight, self.undesired_contact_weight)
        if not all(0 <= weight < float('inf') for weight in weights):
            raise ValueError('Regularization weights must be finite and nonnegative')
        if self.single_robot_playback and (self.num_envs != 1 or self.world_size != 1 or self.curriculum):
            raise ValueError('Single robot playback requires one environment, one device and no curriculum')
        if self.terrain is None and self.num_envs < 9 and not self.single_robot_playback:
            raise ValueError('Each rank needs at least nine environments')
        if not 0 <= self.initial_level <= 5:
            raise ValueError('initial_level must be 0..5')
        if self.initial_course not in range(5):
            raise ValueError('initial_course must be 0..4')
        if min(self.horizon, self.epochs, self.batch_size, self.episode_seconds, self.minibatches, self.sensor_batch_size) <= 0:
            raise ValueError('Training sizes and episode duration must be positive')
        if not isinstance(self.pointcloud_dr, bool):
            raise ValueError('pointcloud_dr must be a boolean')
        if self.vision_delay_min_steps < -1 or self.vision_delay_max_steps < -1:
            raise ValueError('vision_delay steps must be -1 (auto) or nonnegative')
        if self.vision_delay_min_steps >= 0 and self.vision_delay_max_steps >= 0 and self.vision_delay_min_steps > self.vision_delay_max_steps:
            raise ValueError('vision_delay_min_steps must not exceed vision_delay_max_steps')
        if max(self.vision_delay_min_steps, self.vision_delay_max_steps) > 5:
            raise ValueError('vision_delay steps cannot exceed one 10 Hz scan period (5 steps)')
