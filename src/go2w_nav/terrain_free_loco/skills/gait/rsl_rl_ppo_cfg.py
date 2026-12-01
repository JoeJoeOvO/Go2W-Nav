from isaaclab.utils import configclass
from go2w_nav.common.rl.config import BasePPORunnerCfg


@configclass
class Go2WFlatMLPPPORunnerCfg(BasePPORunnerCfg):

    def __post_init__(self) -> None:
        self.experiment_name = "go2w_nav_flat_mlp_v0"


@configclass
class Go2WGaitMLPPPORunnerCfg(Go2WFlatMLPPPORunnerCfg):

    def __post_init__(self) -> None:
        super().__post_init__()
        self.experiment_name = "go2w_nav_gait_flat_mlp_v0"
        self.max_iterations = 5000
        self.policy.noise_std_type = "log"


@configclass
class Go2WGaitPoseMLPPPORunnerCfg(Go2WGaitMLPPPORunnerCfg):

    def __post_init__(self) -> None:
        super().__post_init__()
        self.experiment_name = "go2w_nav_gait_pose_flat_mlp_v0"
