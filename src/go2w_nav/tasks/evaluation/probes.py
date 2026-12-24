from go2w_nav.planner.config import GAIT_VX_LIMIT


def probe(name, allowed, *, gait_vx_max=GAIT_VX_LIMIT):
    """Prescribed calibration commands. Never used as a trained policy."""
    import torch

    if allowed.shape[-1] == 4:
        command = torch.zeros(len(allowed), 6, device=allowed.device)
        skill = torch.zeros(len(allowed), dtype=torch.long, device=allowed.device)
        if name == "rolling":
            skill.fill_(0)
            # Rolling vx decodes [-1, 1] -> [-1.0, 2.4] m/s (midpoint 0.70, half-span 1.70).
            command[:, 0] = (0.75 - 0.70) / 1.70
            command[:, 3] = 0.0
        elif name == "trot":
            skill.fill_(1)
            command[:, 0] = 0.20
            command[:, 3] = 0.15
        elif name in ("bound", "jump"):
            skill.fill_(2)
            command[:, 0] = 0.40
            command[:, 5] = 0.80
        elif name == "climb":
            skill.fill_(3)
        else:
            raise ValueError(f"Unknown Planner probe: {name}")
        return skill, command

    command = torch.zeros(len(allowed), 12, device=allowed.device)
    skill = torch.zeros(len(allowed), dtype=torch.long, device=allowed.device)
    if name == "climb":
        skill.fill_(1)
    elif name in ("rolling", "trot", "bound"):
        command[:, 0] = 0.75 / gait_vx_max
        command[:, 8] = 1 if name == "rolling" else -1
        if name != "rolling":
            command[:, 5 if name == "trot" else 7] = 1
    else:
        raise ValueError(f"Unknown Planner probe: {name}")
    return skill, command
