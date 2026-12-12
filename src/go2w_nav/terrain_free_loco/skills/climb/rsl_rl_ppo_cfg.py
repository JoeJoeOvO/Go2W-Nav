from isaaclab.utils import configclass
from go2w_nav.common.rl.config import BasePPORunnerCfg


@configclass
class Go2WRoughMLPPPORunnerCfg(BasePPORunnerCfg):

    def __post_init__(self) -> None:
        self.experiment_name = "go2w_nav_rough_mlp_v0"
        self.max_iterations = 5000
        self.policy.noise_std_type = "log"
        self.algorithm.learning_rate = 0.0003
        self.algorithm.entropy_coef = 0.008


@configclass
class Go2WHighPlatformMLPPPORunnerCfg(Go2WRoughMLPPPORunnerCfg):
    """Write platform runs separately while allowing Rough warm-starting."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.max_iterations = 5000
        self.experiment_name = "go2w_nav_highplatform_mlp_v0"
        self.resume_experiment_name = "go2w_nav_rough_mlp_v0"
