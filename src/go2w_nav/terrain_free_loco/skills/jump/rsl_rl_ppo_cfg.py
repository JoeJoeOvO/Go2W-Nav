from isaaclab.utils import configclass
from go2w_nav.common.rl.config import BasePPORunnerCfg

# Exact sagittal XZ-plane mirror equivariance for 57-D Jump Actor obs & 16-D Go2W action.
# IsaacLab training joint order:
#   0..3:  [FL_hip, FR_hip, RL_hip, RR_hip]       (swap L<->R, sign -1)
#   4..7:  [FL_thigh, FR_thigh, RL_thigh, RR_thigh] (swap L<->R, sign +1)
#   8..11: [FL_calf, FR_calf, RL_calf, RR_calf]     (swap L<->R, sign +1)
#   12..15:[FL_wheel, FR_wheel, RL_wheel, RR_wheel] (swap L<->R, sign +1)
_LEG12_PERM = [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10]
_LEG12_SIGN = [-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
_ALL16_PERM = _LEG12_PERM + [13, 12, 15, 14]
_ALL16_SIGN = _LEG12_SIGN + [1.0, 1.0, 1.0, 1.0]

GO2W_JUMP_57D_SYMMETRY_CFG = {
    "mirror_loss_coef": 0.5,
    "mirror_obs_perm": (
        [0, 1, 2]                                # base_ang_vel (wx, wy, wz)
        + [3, 4, 5]                              # projected_gravity (gx, gy, gz)
        + [6, 7, 8, 9, 10, 11, 12]               # [vx, vy, wz, phase, h, dx, dy]
        + [13 + i for i in _LEG12_PERM]          # leg joint_pos_rel (12)
        + [25 + i for i in _ALL16_PERM]          # all joint_vel_rel (16)
        + [41 + i for i in _ALL16_PERM]          # last_action (16)
    ),
    "mirror_obs_sign": (
        [-1.0, 1.0, -1.0]                        # wx->-wx, wy->+wy, wz->-wz
        + [1.0, -1.0, 1.0]                       # gx->+gx, gy->-gy, gz->+gz
        + [1.0, -1.0, -1.0, 1.0, 1.0, 1.0, -1.0] # vy->-vy, wz->-wz, dy->-dy
        + _LEG12_SIGN
        + _ALL16_SIGN
        + _ALL16_SIGN
    ),
    "mirror_act_perm": _ALL16_PERM,
    "mirror_act_sign": _ALL16_SIGN,
}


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
        self.algorithm.symmetry_cfg = dict(GO2W_JUMP_57D_SYMMETRY_CFG)
        self.experiment_name = "go2w_nav_parkour_goal_grid_mlp_v0"
        self.resume_experiment_name = self.experiment_name
