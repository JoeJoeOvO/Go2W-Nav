"""Option advantages adapted from OmniBot 3d878f3."""

import torch


def option_advantage(
    rewards, values, bootstrap, done, decision, next_decision, gamma=0.99, lam=0.95, *, transitions=None
):
    """SMDP GAE: discount each 10 Hz tick, apply lambda once per decision.

    A Jump dispatch owns all rewards until its next executable decision or task
    termination. Busy frames are neither independent actions nor PPO samples.
    Incomplete options at the collection tail are explicitly excluded.
    """
    advantages = torch.zeros_like(rewards)
    durations = torch.zeros_like(rewards)
    valid = torch.zeros_like(done)
    total = torch.zeros_like(rewards[0])
    discount = torch.ones_like(total)
    end_value = torch.zeros_like(total)
    next_advantage = torch.zeros_like(total)
    continuing = torch.zeros_like(done[0])
    complete = torch.zeros_like(continuing)
    duration = torch.zeros_like(total)
    for t in reversed(range(len(rewards))):
        end = done[t] | next_decision[t]
        total = rewards[t] + gamma * torch.where(end, 0.0, total)
        discount = torch.where(end, torch.full_like(discount, gamma), gamma * discount)
        duration = torch.where(end, 1.0, duration + 1)
        end_value = torch.where(end, bootstrap[t].masked_fill(done[t], 0.0), end_value)
        continuing = torch.where(end, ~done[t], continuing)
        complete = end | complete
        if transitions is not None:
            transitions[t] = total
        delta = total + discount * end_value - values[t]
        advantage = delta + discount * lam * continuing * next_advantage
        valid[t] = decision[t] & complete
        advantages[t] = torch.where(valid[t], advantage, 0.0)
        durations[t] = duration
        next_advantage = torch.where(decision[t], advantages[t], next_advantage)
    return advantages, advantages + values, valid, durations
