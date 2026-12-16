def probe(name, allowed, started):
    """Prescribed calibration commands. Not reachable from training or scored as a Planner."""
    import torch

    command = torch.zeros(len(allowed), 12, device=allowed.device)
    skill = torch.zeros_like(started, dtype=torch.long)
    command[:, 0] = 0.75
    command[:, 8] = 1
    if name == "climb":
        skill.fill_(1)
        command.zero_()
    elif name == "jump":
        command[:, 3] = 0.5
        trigger = allowed[:, 2] & (~started | ~allowed[:, 0])
        skill[trigger] = 2
        command[trigger] = 0
        started |= trigger
    elif name != "rolling":
        command[:, 8] = -1
        command[:, 5 if name == "trot" else 7] = 1
    return skill, command
