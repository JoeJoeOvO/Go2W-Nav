from __future__ import annotations
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from go2w_nav.common.skill_components.envs.base_velocity import LocomotionTerminationsCfg
from go2w_nav.terrain_free_loco.skills.jump.envs.flat_env_cfg import Go2WCurriculumCfg
from go2w_nav.terrain_free_loco.skills.jump.mdp.terminations import DelayedBadOrientation


@configclass
class Go2WJumpTerminationsCfg(LocomotionTerminationsCfg):
    """Debounce large attitude excursions before terminating a jump episode."""

    bad_orientation = DoneTerm(func=DelayedBadOrientation, params={"limit_angle": 1.0, "delay_steps": 20})


@configclass
class Go2WJumpCurriculumCfg(Go2WCurriculumCfg):
    """Keep the forward-command range fixed throughout jump training."""

    lin_vel_cmd = None
    ang_vel_cmd = None
