from go2w_nav.common.skill_components.envs.base_velocity import LocomotionEventCfg


def navigation_events():
    events = LocomotionEventCfg()
    events.reset_base = None
    events.base_external_force_torque = None
    return events
