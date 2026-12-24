"""Top-down display in the fixed coordinates of the current 16 x 6 m lane."""

import math
from functools import lru_cache

from PIL import Image, ImageDraw

from ..terrains import SIZE, make_lane


class RouteMap:
    # Supersample thin beams and goal rings. Y points up in the display.
    width, height = 304, 114
    scale = 2 * width / SIZE[0]

    @classmethod
    def point(cls, x, y):
        return (round(x * cls.scale), round((SIZE[1] / 2 - y) * cls.scale))

    @lru_cache(maxsize=12)
    def background(self, name, level, variant):
        cfg = self.configs[name]
        lane = make_lane(name, level, variant, cfg.map_seed, cfg.split, cfg.geometry)
        image = Image.new("RGBA", (2 * self.width, 2 * self.height), "#0E1723")
        draw = ImageDraw.Draw(image)
        # Project the actual collision triangles from low to high, including pit floors.
        faces = []
        for mesh in lane.meshes:
            for tri in mesh.triangles:
                faces.append((float(tri[:, 2].mean()), tri))
        for z, tri in sorted(faces, key=lambda pair: pair[0]):
            f = max(-1, min(1, z * 1.8))
            color = (int(62 + 48*f), int(83 + 59*f), int(104 + 65*f))
            draw.polygon([self.point(x, y - SIZE[1] / 2) for x, y, _ in tri], fill=color)
        for i in range(1, 16):
            x = round(i * self.scale)
            draw.line((x, 0, x, 7 if i % 4 == 0 else 3), fill="#A4B7C7", width=2)
        return image

    def __init__(self):
        self.configs = {}
        self.path = []

    def reset(self, env):
        cfg = env.config
        self.configs[cfg.terrain] = cfg
        self.base = self.background(cfg.terrain, int(env.level[0]), int(env.variant[0]))
        self.path.clear()
        course = env.course
        count = int(course.counts[course.tile[0]])
        self.goals = course.targets[0, :count, :2].tolist() if course.randomized and not course.final_goal_only else []

    def update(self, env):
        root = env.robot.data
        x, y, _ = (root.root_pos_w[0] - env.origin[0]).tolist()
        w, qx, qy, qz = root.root_quat_w[0].tolist()
        yaw = math.atan2(2 * (w*qz + qx*qy), 1 - 2 * (qy*qy + qz*qz))
        pos = self.point(x, y)
        if not self.path or self.path[-1] != pos:
            self.path.append(pos)
        image = self.base.copy()
        draw = ImageDraw.Draw(image)

        def mark(p, radius, fill, outline):
            u, v = p
            draw.ellipse((u-radius, v-radius, u+radius, v+radius), fill, outline, width=3)

        if len(self.path) > 1:
            draw.line(self.path, fill="#0D3545", width=9)
            draw.line(self.path, fill="#54EAFF", width=5)
        mark(self.path[0], 7, "#09283B", "#54EAFF")
        stage = int(env.course.stage[0])
        for goal in self.goals[stage+1:]:
            mark(self.point(*goal), 6, "#293D4E", "#DEE7EF")
        target = self.point(*env.course.goal()[0, :2].tolist())
        mark(target, 13, None, "#63FA9A")
        mark(target, 5, "#63FA9A", "#63FA9A")
        u, v = pos
        arrow = [(u + r*math.cos(yaw+a), v - r*math.sin(yaw+a))
                 for r, a in ((17, 0), (13, 2.42), (7, math.pi), (13, -2.42))]
        draw.polygon(arrow, fill="#FFD379", outline="#1A2635", width=2)
        return image.resize((self.width, self.height), Image.Resampling.LANCZOS)
