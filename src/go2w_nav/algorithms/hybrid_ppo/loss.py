"""Clipped hybrid objective adapted from OmniBot 3d878f3."""

import torch


def ppo_loss_terms(log_prob, value, old_log_prob, old_value, returns, advantage, entropy_bonus):
    """Tensor-only PPO loss, shared by eager and optional full-graph compilation."""
    log_ratio = log_prob - old_log_prob
    ratio = log_ratio.clamp(-20, 20).exp()
    with torch.no_grad():
        kl = ((ratio - 1) - log_ratio).mean()
    policy_loss = -torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage).mean()
    clipped = old_value + (value - old_value).clamp(-0.2, 0.2)
    value_loss = 0.5 * torch.maximum((value - returns).square(), (clipped - returns).square()).mean()
    loss = policy_loss + value_loss - entropy_bonus.mean()
    clip_fraction = ((ratio - 1).abs() > 0.2).float().mean()
    return loss, policy_loss, value_loss, kl, clip_fraction
