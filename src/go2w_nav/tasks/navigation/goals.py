import torch


def current_goal(gate):
    x, z = gate[:, :2].unbind(-1)
    return torch.stack((x, torch.zeros_like(x), z), -1)
