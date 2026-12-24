"""Local single-terrain and Mixed checkpoint catalogs and fixed-level replay profiles."""

import math
from dataclasses import replace
from pathlib import Path

from go2w_nav.planner.config import (
    ARCHIVE_VERSION, GAIT3_VERSION, PREVIOUS_GAIT_VX_LIMIT, PROFILE_NAMES, VERSION, PlannerConfig, resolve_run,
)
from go2w_nav.planner.skill_interface.gait3 import GAIT3_HASHES, GAIT3_SKILL_NAMES

# Display order also determines the columns of the combined Isaac Lab terrain.
LABELS = {
    "flat": "Flat",
    "random_rough": "Rough",
    "hf_pyramid_slope_inv": "Slope up",
    "hf_pyramid_slope": "Slope down",
    "pyramid_stairs_inv": "Stairs Up",
    "pyramid_stairs": "Stairs Down",
    "boxes": "Boxes",
    "gap": "Gap",
    "high_platform": "High platform",
    "low_pass": "Low pass",
    "bar": "Bar",
    "slanted_landing": "Slanted landing",
    "stepping_stones": "Stepping stones",
    "boulder": "Boulder",
    "double_bridge": "Double bridge",
    "obstacle_field": "Obstacle field",
}


WHEELS = ("FL", "FR", "RL", "RR")
REPLAY_SKILLS = {
    GAIT3_VERSION: 4,
    ARCHIVE_VERSION: 3,
    VERSION: 2,
    "go2w-gait-only-f4f5d7e/10hz/67+3/12": 1,
}


def skill_detail(index, command, air_time, *, skill_set="default"):
    """Physical units for the currently executing skill, including held Gait commands."""
    if skill_set == "gait3":
        if index == 0:
            roll, pitch = map(math.degrees, command[4:6])
            return f"Roll  H {command[3]:.2f} m    R {roll:+.0f}°    P {pitch:+.0f}°"
        if index == 1:
            return f"Trot  H {command[3]:.2f} m    {command[4]:.1f} Hz    Clr {command[5]:.2f} m"
        if index == 2:
            return f"Bound  {command[3]:.1f} Hz    Clr {command[4]:.2f} m    Air {command[5]:.2f}"
        return f"Target Vx {command[0]:+.2f} m/s    /    CMD after ramp"
    if index == 0:
        frequency = "Roll" if command[8] == 1 else f"{command[4]:.1f} Hz"
        roll, pitch = map(math.degrees, command[10:12])
        return f"Cmd  H {command[3]:.2f} m    {frequency}    R {roll:+.0f}°    P {pitch:+.0f}°"
    if index == 1:
        return f"Target Vx {command[0]:+.2f} m/s    /    CMD after ramp"
    h, x, y = command[1:4]
    return f"H {h:.2f}   X {x:.2f}   Y {y:+.2f} m    Air {air_time:.2f} s"


class ReplayTelemetry:
    """Read the last 50 Hz skill command and the resulting state at each Planner tick."""

    def __init__(self, skills):
        names = [skills.sensor.body_names[i] for i in skills.contact_ids]
        self.order = [names.index(name + "_foot") for name in WHEELS]
        self.velocity = None
        # Climb and Jump pack delivered vx, vy, wz after angular velocity and gravity.
        # Tap the actual inputs to include ramping and pre-step Jump heading correction.
        hook_start = 3 if getattr(skills, "skill_set", "default") == "gait3" else 1
        self.hooks = [model.register_forward_pre_hook(self._capture) for model in skills.models[hook_start:]]

    def _capture(self, model, inputs):
        self.velocity = inputs[0][0, 6:9]

    def close(self):
        for hook in self.hooks:
            hook.remove()

    def read(self, env):
        import torch

        skills, data = env.skills, env.robot.data
        index = int(skills.skill[0])
        command = skills.command[0]
        is_gait3 = getattr(skills, "skill_set", "default") == "gait3"
        velocity = command[:3] if (index < 3 if is_gait3 else index == 0) else self.velocity
        values = torch.cat((
            velocity, data.root_lin_vel_b[0, :2], data.root_ang_vel_b[0, 2:3],
            data.projected_gravity_b[0], skills.contacts()[0], skills.air_time[:1],
            env.episode_return[:1], command,
        )).tolist()
        gx, gy, gz = values[6:9]
        roll = math.degrees(math.atan2(-gy, -gz))
        pitch = math.degrees(math.asin(max(-1, min(1, gx))))
        contacts = [bool(values[9 + i]) for i in self.order]
        detail = skill_detail(index, values[15:], values[13], skill_set=getattr(skills, "skill_set", "default"))
        return values[:3], values[3:6], roll, pitch, contacts, values[14], detail


def _checkpoints(run):
    for path in run.glob("checkpoint_*.pt"):
        suffix = path.stem.removeprefix("checkpoint_")
        if suffix.isdecimal() and path.is_file():
            yield int(suffix), path


def mixed_batches(root: Path):
    """Available global minibatch sizes, including unflattened torchrun outputs."""
    return sorted(
        int(p.name[5:]) for p in root.glob("mixed*")
        if p.is_dir() and p.name[5:].isdecimal()
        and any(next(_checkpoints(d), None) is not None for d in (p, p / "rank0"))
    )


def catalog(root: Path, mixed=None):
    """Only index numbered checkpoints from this run, including resumed attempts."""
    if mixed is not None:
        folder = root / f"mixed{mixed}"
        # Published/legacy archives use flat files. Read rank0 only for distributed runs.
        shared = dict(_checkpoints(folder / "rank0"))
        shared.update(_checkpoints(folder))
        return {name: shared for name in LABELS}
    if (root / "single").is_dir():
        root = root / "single"
    found = {name: {} for name in LABELS}
    for name, steps in found.items():
        for folder in dict.fromkeys((PROFILE_NAMES.get(name, name), name)):
            for run in [root / folder, *sorted(root.glob(folder + ".try[0-9][0-9]"))]:
                steps.update(_checkpoints(run))
    return found


def _playback_config(cfg, args):
    cfg = replace(
        cfg,
        num_envs=1,
        seed=args.seed,
        split=args.split,
        initial_level=args.level,
        nav_level=args.nav_level,
        curriculum=False,
        single_robot_playback=True,
    )
    cfg.validate()
    return cfg


def profile(name, args):
    return _playback_config(PlannerConfig.from_mapping(resolve_run(name, None, None)[0]), args)


def policy(path, name, iteration, args, mixed=None):
    """Never infer a checkpoint's terrain from the file name alone."""
    import torch

    from go2w_nav.planner.networks.actor_critic import NavigationActorCritic
    from go2w_nav.planner.skill_interface.loader import ARCHIVE_HASHES

    saved = torch.load(path, map_location="cpu", weights_only=True)
    count = REPLAY_SKILLS.get(saved.get("version"))
    is_gait3 = count == 4
    expected_hashes = GAIT3_HASHES if is_gait3 else ARCHIVE_HASHES[: (count or 0)]
    if count is None or tuple(saved.get("skills", ())) != expected_hashes:
        raise ValueError("Planner version or frozen skill hashes differ")
    if mixed is not None and count == 1:
        raise ValueError("Gait-only checkpoints are single-terrain")
    skill_names = list(GAIT3_SKILL_NAMES) if is_gait3 else ["gait", "climb", "jump"][:count]
    if list(saved.get("enabled_skills", skill_names)) != skill_names:
        raise ValueError("Unexpected skill order")
    if mixed is None:
        if saved.get("mixed16") or "terrain_configs" in saved or saved["config"]["terrain"] != name:
            raise ValueError("Expected a single-terrain checkpoint for " + name)
        configs = {name: saved["config"]}
    else:
        configs = saved.get("terrain_configs", {})
        if not saved.get("mixed16") or set(configs) != set(LABELS):
            raise ValueError("Expected a shared 16-terrain checkpoint")
        if saved["ppo"]["batch_size"] * saved.get("world", 1) != mixed:
            raise ValueError("Mixed mini-batch size does not match the selected group")
    if saved["iteration"] != iteration:
        raise ValueError("Iteration does not match file name")
    # A shared actor stays loaded across terrain changes. Check each route before first use.
    # Old checkpoints have the same network shape but mapped Climb to 0.5–1.0 m/s.
    for settings in configs.values():
        settings.setdefault("gait_vx_max", PREVIOUS_GAIT_VX_LIMIT)
        settings.setdefault("climb_vx_max", 1.0)
        course = settings.setdefault("course", {})
        course.setdefault("navigation_version", 1)
        course.setdefault("final_stop_speed", None)
        course.setdefault("strict_finish", False)
        course.setdefault("terminate_pit_contacts", True)
        course.pop("explore_fraction", None)
        reward = settings.setdefault("reward", {})
        reward.pop("skill_switch", None)
        reward.setdefault("pit_contact", 0.0)
        reward.setdefault("pit_wall", 0.0)
        if "power" not in reward:
            reward.setdefault("power", 0.0)
            reward.setdefault("angular_pitch", reward.get("angular", 0.02))
            reward.setdefault("impact_threshold", 1.0)
            reward.setdefault("leg_vel", 0.0)
            reward.setdefault("leg_collision", 0.0)
            reward.setdefault("base_collision", 0.0)
    cfg = PlannerConfig.from_mapping(configs[name])
    rewards = {}
    for terrain, settings in configs.items():
        trained = _playback_config(PlannerConfig.from_mapping(settings), args)
        rewards[terrain] = trained.reward
        expected = replace(
            profile(terrain, args),
            gait_vx_max=cfg.gait_vx_max,
            climb_vx_max=cfg.climb_vx_max,
            skill_set=cfg.skill_set,
            pointcloud_dr=trained.pointcloud_dr,
            vision_delay_min_steps=trained.vision_delay_min_steps,
            vision_delay_max_steps=trained.vision_delay_max_steps,
            reward=trained.reward,
        )
        expected.course = replace(
            expected.course,
            navigation_version=cfg.course.navigation_version,
            goal_radii=cfg.course.goal_radii,
            final_stop_speed=cfg.course.final_stop_speed,
            strict_finish=cfg.course.strict_finish,
            terminate_pit_contacts=cfg.course.terminate_pit_contacts,
        )
        if trained != expected:
            raise ValueError(f"Training profile differs from this replay world for {terrain}")
    model = NavigationActorCritic(
        4 if cfg.scan_delta else 0,
        cfg.categorical_gait,
        archive_jump=(count == 3),
        skill_set=("gait3" if is_gait3 else "default"),
    )
    if count == 1:
        # Preserve the exact trained heads and use strict state-dict validation.
        # Single-skill checkpoints have no learned routing parameters.
        class GaitOnlyRoute(torch.nn.Module):
            def forward(self, features):
                return features.new_zeros((len(features), 1))

        model.skill_head = GaitOnlyRoute()
        model.cmd_dims = model.cmd_dims[:1]
        model.cmd_heads = model.cmd_heads[:count]
        model.log_std = model.log_std[:count]
    model.gait_vx_max = cfg.gait_vx_max
    model.climb_vx_max = cfg.climb_vx_max
    model.replay_course = cfg.course
    model.replay_rewards = rewards
    model.load_state_dict(saved["model"])
    if not all(torch.isfinite(x).all() for x in model.parameters()):
        raise ValueError("Non-finite policy weights")
    return model.eval().requires_grad_(False)


def surface_colors(triangles):
    """Use the same matte palette on every terrain. No changes to mesh or physics."""
    import numpy as np

    edges = triangles[:, 1:] - triangles[:, :1]
    normals = np.cross(edges[:, 0], edges[:, 1])
    up = normals[:, 2] / np.maximum(np.linalg.norm(normals, axis=1), 1e-10)
    height = np.clip(triangles[:, :, 2].mean(axis=1), -1.0, 1.0)
    # Dark slate walls, cool concrete on top, lighter at higher elevations.
    wall = np.array([0.052, 0.075, 0.096])
    floor = np.array([0.26, 0.29, 0.31]) + height[:, None] * 0.20
    blend = np.clip((up - 0.15) / 0.72, 0, 1)[:, None]
    return (wall + blend * (floor - wall)).astype(np.float32)


def _shade_terrain(stage):
    import numpy as np
    from pxr import Sdf, UsdGeom, UsdShade, Vt

    mesh = UsdGeom.Mesh.Get(stage, "/World/ground/terrain/mesh")
    points = np.asarray(mesh.GetPointsAttr().Get())
    faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    colors = mesh.GetDisplayColorPrimvar()
    colors.SetInterpolation(UsdGeom.Tokens.uniform)
    colors.Set(Vt.Vec3fArray.FromNumpy(surface_colors(points[faces])))

    material = "/World/ground/terrain/visualMaterial"
    shader = UsdShade.Shader.Get(stage, material + "/Shader")
    reader = UsdShade.Shader.Define(stage, material + "/SurfaceColor")
    reader.CreateIdAttr("UsdPrimvarReader_float3")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("displayColor")
    result = reader.CreateOutput("result", Sdf.ValueTypeNames.Float3)
    shader.GetInput("diffuseColor").ConnectToSource(result)


def make_environment(args):
    from ..environment import NavigationEnv
    from ..terrains import world_config
    from ..navigation.gates import Course

    configs = {name: profile(name, args) for name in LABELS}

    class PanelEnv(NavigationEnv):
        @staticmethod
        def _env_cfg(config, device):
            cfg = NavigationEnv._env_cfg(config, device)
            cfg.scene.terrain.terrain_generator = world_config(configs)
            cfg.scene.terrain.visual_material.diffuse_color = (0.26, 0.29, 0.31)
            cfg.scene.terrain.visual_material.roughness = 0.94
            cfg.ui_window_class_type = None
            return cfg

        def __init__(self):
            super().__init__(configs["flat"], args.device)
            _shade_terrain(self.env.sim.stage)
            self.grids = dict(zip(configs, self.terrain.terrain_origins.split(self.config.variants, dim=1)))
            self.routes = {name: Course(replace(cfg), self.ids) for name, cfg in configs.items()}

        def select(self, name, level, nav, course=None, reward=None):
            # Checkpoints share the meshes, but may use different waypoint rules.
            course = course or configs[name].course
            if self.routes[name].c.course != course:
                self.routes[name] = Course(replace(configs[name], course=course), self.ids)
            self.config = self.routes[name].c
            self.config.reward = reward or configs[name].reward
            self.config.initial_level = level
            self.config.nav_level = nav
            self.course = self.routes[name]
            self.terrain.terrain_origins = self.grids[name]
            self.level.fill_(level)
            self.reset(self.ids)

    return PanelEnv()
