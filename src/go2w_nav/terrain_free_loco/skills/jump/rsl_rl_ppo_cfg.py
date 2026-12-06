from isaaclab.utils import configclass
from go2w_nav.common.rl.config import BasePPORunnerCfg


@configclass
class Go2WFlatMLPPPORunnerCfg(BasePPORunnerCfg):

    def __post_init__(self) -> None:
        self.experiment_name = "go2w_nav_flat_mlp_v0"


@configclass
class Go2WParkourFixedTargetTunedMLPPPORunnerCfg(Go2WFlatMLPPPORunnerCfg):

    def __post_init__(self) -> None:
        super().__post_init__()
        self.max_iterations = 5000
        self.experiment_name = "go2w_nav_parkour_fixed_target_tuned_mlp_v0"
        self.resume_experiment_name = self.experiment_name
        self.policy.init_noise_std = 0.6
        self.algorithm.entropy_coef = 0.003


@configclass
class Go2WParkourGoalGridMLPPPORunnerCfg(Go2WParkourFixedTargetTunedMLPPPORunnerCfg):

    def __post_init__(self) -> None:
        super().__post_init__()
        self.max_iterations = 6000
        self.policy.noise_std_type = "log"
        self.algorithm.entropy_coef = 0.002
        self.experiment_name = "go2w_nav_parkour_goal_grid_mlp_v0"
        self.resume_experiment_name = self.experiment_name
