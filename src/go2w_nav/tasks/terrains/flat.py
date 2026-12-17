"""Unobstructed track. Difficulty changes the goal distance only."""

from .base import SPAWN

DISTANCES = (3.0, 4.5, 6.0, 7.5, 9.0, 11.0)
LATERAL = (0.20, 0.45, 0.85, 1.25, 1.70, 2.10)


def build(lane, terrain, level, shift, rng, params):
    lane.slab(0, 16, 0)
    x = SPAWN + shift + DISTANCES[level]
    lane.gate(x, 0, x - 1.5, x + 1.5)
