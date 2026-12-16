"""Ordered wheel-support regions and mesh construction share lane coordinates."""

from dataclasses import dataclass, field

import trimesh

SPAWN = 1.5
SIZE = (16.0, 6.0)


@dataclass
class Lane:
    meshes: list = field(default_factory=list)
    gates: list = field(default_factory=list)
    pit: tuple = (-10.0, -10.0)
    obstacle_start: float = 4.0

    def slab(self, a, b, z, base=-1.3, y=0.0, width=6.0):
        m = trimesh.creation.box(extents=(b - a, width, z - base))
        m.apply_translation(((a + b) / 2, y + 3, (base + z) / 2))
        self.meshes.append(m)

    def gate(self, target, z, left, right, strict=False, ceiling=10.0):
        self.gates.append([target, z, left, right, float(strict), ceiling])
