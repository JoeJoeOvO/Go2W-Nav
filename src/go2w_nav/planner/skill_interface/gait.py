"""Phase templates, four wheel clocks and 12D Gait commands."""

import math

import torch

from go2w_nav.planner.config import GAIT_VX_LIMIT

# Standard normal quantile for 2/3 at the initial log sigma -1.
ROLL_THRESHOLD = math.tanh(0.4307273 * math.exp(-1))


def gait_bounds(reference, legacy=False, *, gait_vx_max=GAIT_VX_LIMIT):
    vx, vy = (1.0, 0.5) if legacy else (gait_vx_max, 1.0)
    return (
        reference.new_tensor([-vx, -vy, -math.pi, 0.22, 1.5, 0, 0, 0, 0.5, 0]),
        reference.new_tensor([vx, vy, math.pi, 0.46, 4, 0.5, 0.5, 0.5, 1, 0.1]),
    )


def foot_offsets(parameters):
    a, b, c = parameters.unbind(-1)
    return torch.stack((b + c, a + c, a, b), -1)


def gait_clocks(phase, command):
    raw = torch.remainder(phase[:, None] + foot_offsets(command[:, 5:8]), 1)
    # The retained stepping duty factor is .5; rolling clocks are exactly zero.
    return torch.where(command[:, 8:9] == 1, 0.0, torch.sin(2 * torch.pi * raw))


def gait_command(u, tensors, max_yaw_rate, yaw_limit):
    low, high = gait_bounds(u) if tensors is None else (tensors["gait_low"], tensors["gait_high"])
    command = low + (u[:, :10] + 1) * (high - low) / 2
    if max_yaw_rate is not None:
        command[:, 2] = yaw_limit * u[:, 2]
    rolling = u[:, 8] > ROLL_THRESHOLD
    centers = u.new_tensor([[0.5, 0, 0], [0, 0, 0.5]]) if tensors is None else tensors["gait_centers"]
    which = ((command[:, None, 5:8] - centers[None]).square().sum(-1)).argmin(-1)
    center = torch.where(rolling[:, None], 0, centers[which])
    noise = u[:, 5:8] * (5 / 360)
    errors = foot_offsets(noise)
    spread = errors.amax(-1) - errors.amin(-1)
    noise *= ((10 / 360) / spread.clamp_min(1e-8)).clamp_max(1)[:, None]
    command[:, 5:8] = center + noise  # Signed offsets, never wrap before actor input.
    command[:, 8] = torch.where(rolling, 1.0, 0.5)
    command[:, 9] *= ~rolling
    command[rolling, 4:8] = command.new_tensor([2.5, 0, 0, 0])
    return torch.cat((command, u[:, 10:12] * (math.pi / 9)), -1)
