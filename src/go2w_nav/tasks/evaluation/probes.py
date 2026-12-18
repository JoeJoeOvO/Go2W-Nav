def probe(name, allowed):
    """Prescribed calibration commands. Never used as a trained policy."""
    import torch

    from go2w_nav.planner.skill_interface.gait import GAIT_VX_LIMIT

    command = torch.zeros(len(allowed), 12, device=allowed.device)
    skill = torch.zeros(len(allowed), dtype=torch.long, device=allowed.device)
    if name == "climb":
        skill.fill_(1)
    elif name in ("rolling", "trot", "bound"):
        command[:, 0] = 0.75 / GAIT_VX_LIMIT
        command[:, 8] = 1 if name == "rolling" else -1
        if name != "rolling":
            command[:, 5 if name == "trot" else 7] = 1
    else:
        raise ValueError(f"Unknown Planner probe: {name}")
    return skill, command
