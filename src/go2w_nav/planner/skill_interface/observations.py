"""Frozen policy observation packing in original asset order."""

import torch


def common_actor_observation(angular_velocity, gravity, joint_position, joint_velocity, previous):
    prefix = torch.cat((angular_velocity.clamp(-100, 100) * 0.2, gravity.clamp(-100, 100)), -1)
    suffix = torch.cat(
        (joint_position.clamp(-100, 100), joint_velocity.clamp(-100, 100) * 0.05, previous.clamp(-100, 100)), -1
    )
    return prefix, suffix


def pack_actor_observation(index, prefix, suffix, command, clocks=None, scales=None):
    if index == 0:
        if scales is None:
            scales = command.new_tensor([2, 2, 0.25, 2, 1, 1, 1, 1, 1, 1, 1, 1])
        return torch.cat((prefix, command * scales, suffix, clocks), -1)
    return torch.cat((prefix, command.clamp(-100, 100) if index == 1 else command, suffix), -1)


def actor_observation(index, angular_velocity, gravity, joint_position, joint_velocity, previous, command, clocks=None):
    prefix, suffix = common_actor_observation(angular_velocity, gravity, joint_position, joint_velocity, previous)
    return pack_actor_observation(index, prefix, suffix, command, clocks)
