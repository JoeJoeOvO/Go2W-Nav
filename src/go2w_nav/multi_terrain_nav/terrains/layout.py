"""Shared geometry specification, indexed by level * 9 + instance, independent of Isaac Lab."""
from dataclasses import dataclass

import numpy as np

from ..config import NINE_FAMILIES


LEVELS = 6
INSTANCES = 9
SIZE = 16.
# Same order and random streams as the nine-map design preview. Names describe mesh polarity.
DISPLAY_ORDER = (1, 0, 2, 5, 4, 3, 6, 7, 8)


@dataclass(frozen=True)
class Tile:
    level: int
    instance: int
    slot: int
    seed: int
    difficulty: float
    x: float = 0.
    y: float = 0.
    # Stairs: tread and center width. Slopes: center width in width_y.
    # Gap: widths of the two trenches. Other obstacles: footprint dimensions.
    width_x: float = 0.
    width_y: float = 0.
    height: float = 0.


def course_layout(name, seed):
    family = DISPLAY_ORDER.index(NINE_FAMILIES.index(name))
    slots = np.random.default_rng(seed + 1_000_003 + 997 * family).permutation(LEVELS * INSTANCES)
    tiles = []
    for j, slot in enumerate(slots):
        level, instance = divmod(j, INSTANCES)
        tile_seed = (seed + 10000 * family + 83 * j) % 2**32
        rng = np.random.default_rng(tile_seed)
        d = (level + rng.uniform(.01, .99)) / LEVELS
        args = level, instance, int(slot), tile_seed, d
        if name.startswith('pyramid_stairs'):
            tile = Tile(*args, width_x=round(rng.uniform(.27, .35), 3),
                        width_y=round(rng.uniform(3., 3.75), 2), height=.05 + .18*d)
        elif name.startswith('hf_pyramid_slope'):
            tile = Tile(*args, width_y=round(rng.uniform(1.9, 2.8), 2))
        elif name == 'gap':
            tile = Tile(*args, round(rng.uniform(-1.4, 1.4), 2), round(rng.uniform(-1.4, 1.4), 2),
                        round(.2 + .4*d, 5), round(.2 + .4*(level + rng.uniform(.01, .99))/LEVELS, 5))
        elif name in ('low_pass', 'high_platform'):
            low = name == 'low_pass'
            tile = Tile(*args, round(rng.uniform(-1.7, 1.7), 2), round(rng.uniform(-2.3, 2.3), 2),
                        round(rng.uniform(2., 3.2) if low else rng.uniform(1.8, 3.), 2),
                        round(rng.uniform(3., 4.2) if low else rng.uniform(1.8, 3.2), 2),
                        round(.65 - .25*d if low else .2 + .4*d, 5))
        else:
            tile = Tile(*args, height=round(.05 + .05*d, 5) if name == 'random_rough' else .05 + .15*d)
        tiles.append(tile)
    return tiles
