"""Self-contained training-URDF Go2W MuJoCo XML and procedural multi-terrain builders for Sim2Sim."""
from __future__ import annotations

import math
import numpy as np

# Exact training-USD physics model (total mass 19.5230 kg, torso collision half-extents 0.1881 x 0.04675 x 0.057 m)
# with robot collision geoms in group=1 (visible in Renderer, excluded from group=0 terrain lidar raycasts),
# fixed calf lower collision boxes merged directly into `*_calf` (zero spurious massless-body density synthesis),
# and 16 torque motors in exact Unitree SDK order: FR(0..2), FL(3..5), RR(6..8), RL(9..11), wheels FR,FL,RR,RL(12..15).
_ROBOT_BODY_XML = """
    <body name="base_link" pos="{spawn_x} {spawn_y} {spawn_z}" quat="{spawn_qw} 0 0 {spawn_qz}">
      <freejoint name="root" />
      <inertial mass="6.921" pos="0.021112 0 -0.005366" fullinertia="0.02448 0.098077 0.107 0.00012166 0.0014849 -3.12E-05" />
      <geom name="base_collision" pos="0 0 0" type="box" size="0.1881 0.04675 0.057" group="1" rgba="0.20 0.24 0.30 1" />
      <geom name="base_shell_vis" pos="0 0 0" type="box" size="0.1881 0.088 0.055" contype="0" conaffinity="0" group="1" rgba="0.20 0.24 0.30 1" />
      <geom name="mid360_dome" pos="0.29 0 0.09" euler="0 0.785398 0" type="cylinder" size="0.032 0.026" contype="0" conaffinity="0" group="1" rgba="0.10 0.68 0.88 1" />
      <geom name="Head_upper_collision_0" pos="0.285 0 0.01" group="1" rgba="0.14 0.16 0.20 1" type="sphere" size="0.058" />
      <geom name="Head_lower_collision_0" pos="0.293 0 -0.06" group="1" rgba="0.22 0.26 0.32 1" type="sphere" size="0.055" />

      <body name="FL_hip" pos="0.1934 0.0465 0">
        <joint name="FL_hip_joint" type="hinge" axis="1 0 0" range="-1.0472 1.0472" armature="0.01" />
        <inertial mass="0.678" pos="-0.0054 0.00194 -0.000105" fullinertia="0.00048 0.000884 0.000596 -3.01E-06 1.11E-06 -1.42E-06" />
        <geom name="FL_hip_collision_0" pos="0 0.08 0" euler="1.5707963267948966 0 0" group="1" rgba="0.35 0.40 0.46 1" type="sphere" size="0.046" />
        <body name="FL_thigh" pos="0 0.0955 0">
          <joint name="FL_thigh_joint" type="hinge" axis="0 1 0" range="-1.5707963267948966 3.4907" armature="0.01" />
          <inertial mass="1.152" pos="-0.00374 -0.0223 -0.0327" fullinertia="0.00584 0.0058 0.00103 8.72E-05 -0.000289 0.000808" />
          <geom name="FL_thigh_collision_0" pos="0 0 -0.1065" euler="0 1.5707963267948966 0" group="1" rgba="0.58 0.63 0.70 1" type="box" size="0.095 0.016 0.020" />
          <body name="FL_calf" pos="0 0 -0.213">
            <joint name="FL_calf_joint" type="hinge" axis="0 1 0" range="-2.7227 -0.83776" armature="0.01" />
            <inertial mass="0.154" pos="0.00548 -0.000975 -0.115" fullinertia="0.00108 0.0011 3.29E-05 3.4E-07 1.72E-05 8.28E-06" />
            <geom name="FL_calf_collision_0" pos="0.008 0 -0.06" euler="0 -0.21 0" group="1" rgba="0.45 0.50 0.56 1" type="box" size="0.014 0.014 0.065" />
            <geom name="FL_calflower_collision_0" pos="0.020 0 -0.148" euler="0 0.05 0" type="box" size="0.012 0.012 0.035" group="1" rgba="0.45 0.50 0.56 1" />
            <geom name="FL_calflower1_collision_0" pos="0.008013 0 -0.187450" euler="0 0.53 0" type="box" size="0.0155 0.0155 0.015" group="1" rgba="0.45 0.50 0.56 1" />
            <body name="FL_foot_motor" pos="0 0.01 -0.2264">
              <inertial mass="0.646" pos="0 0 0" fullinertia="0.001 0.0016 0.001 0 0 0" />
            </body>
            <body name="FL_foot" pos="0 0 -0.2264">
              <joint name="FL_wheel_joint" type="hinge" axis="0 1 0" armature="0.01" />
              <inertial mass="0.5205" pos="0 0.06 0" fullinertia="0.0007 0.0012 0.0007 0 0 0" />
              <geom name="FL_foot_collision_0" pos="0 0.048 0" euler="1.5707963267948966 0 0" group="1" rgba="0.14 0.15 0.17 1" type="cylinder" size="0.086 0.0225" />
              <geom name="FL_spoke" pos="0 0.072 0" type="box" size="0.058 0.003 0.010" contype="0" conaffinity="0" group="1" rgba="0.88 0.62 0.16 1" />
            </body>
          </body>
        </body>
      </body>

      <body name="FR_hip" pos="0.1934 -0.0465 0">
        <joint name="FR_hip_joint" type="hinge" axis="1 0 0" range="-1.0472 1.0472" armature="0.01" />
        <inertial mass="0.678" pos="-0.0054 -0.00194 -0.000105" fullinertia="0.00048 0.000884 0.000596 3.01E-06 1.11E-06 1.42E-06" />
        <geom name="FR_hip_collision_0" pos="0 -0.08 0" euler="1.5707963267948966 0 0" group="1" rgba="0.35 0.40 0.46 1" type="sphere" size="0.046" />
        <body name="FR_thigh" pos="0 -0.0955 0">
          <joint name="FR_thigh_joint" type="hinge" axis="0 1 0" range="-1.5707963267948966 3.4907" armature="0.01" />
          <inertial mass="1.152" pos="-0.00374 0.0223 -0.0327" fullinertia="0.00584 0.0058 0.00103 -8.72E-05 -0.000289 -0.000808" />
          <geom name="FR_thigh_collision_0" pos="0 0 -0.1065" euler="0 1.5707963267948966 0" group="1" rgba="0.58 0.63 0.70 1" type="box" size="0.095 0.016 0.020" />
          <body name="FR_calf" pos="0 0 -0.213">
            <joint name="FR_calf_joint" type="hinge" axis="0 1 0" range="-2.7227 -0.83776" armature="0.01" />
            <inertial mass="0.154" pos="0.00548 0.000975 -0.115" fullinertia="0.00108 0.0011 3.29E-05 -3.4E-07 1.72E-05 -8.28E-06" />
            <geom name="FR_calf_collision_0" pos="0.01 0 -0.06" euler="0 -0.2 0" group="1" rgba="0.45 0.50 0.56 1" type="box" size="0.014 0.014 0.065" />
            <geom name="FR_calflower_collision_0" pos="0.020 0 -0.148" euler="0 0.05 0" type="box" size="0.012 0.012 0.035" group="1" rgba="0.45 0.50 0.56 1" />
            <geom name="FR_calflower1_collision_0" pos="0.008013 0 -0.187450" euler="0 0.53 0" type="box" size="0.0155 0.0155 0.015" group="1" rgba="0.45 0.50 0.56 1" />
            <body name="FR_foot_motor" pos="0 -0.01 -0.2264">
              <inertial mass="0.646" pos="0 0 0" fullinertia="0.001 0.0016 0.001 0 0 0" />
            </body>
            <body name="FR_foot" pos="0 0 -0.2264">
              <joint name="FR_wheel_joint" type="hinge" axis="0 1 0" armature="0.01" />
              <inertial mass="0.5205" pos="0 -0.06 0" fullinertia="0.0007 0.0012 0.0007 0 0 0" />
              <geom name="FR_foot_collision_0" pos="0 -0.048 0" euler="1.5707963267948966 0 0" group="1" rgba="0.14 0.15 0.17 1" type="cylinder" size="0.086 0.0225" />
              <geom name="FR_spoke" pos="0 -0.072 0" type="box" size="0.058 0.003 0.010" contype="0" conaffinity="0" group="1" rgba="0.88 0.62 0.16 1" />
            </body>
          </body>
        </body>
      </body>

      <body name="RL_hip" pos="-0.1934 0.0465 0">
        <joint name="RL_hip_joint" type="hinge" axis="1 0 0" range="-1.0472 1.0472" armature="0.01" />
        <inertial mass="0.678" pos="0.0054 0.00194 -0.000105" fullinertia="0.00048 0.000884 0.000596 3.01E-06 -1.11E-06 -1.42E-06" />
        <geom name="RL_hip_collision_0" pos="0 0.08 0" euler="1.5707963267948966 0 0" group="1" rgba="0.35 0.40 0.46 1" type="sphere" size="0.046" />
        <body name="RL_thigh" pos="0 0.0955 0">
          <joint name="RL_thigh_joint" type="hinge" axis="0 1 0" range="-0.5236 4.5379" armature="0.01" />
          <inertial mass="1.152" pos="-0.00374 -0.0223 -0.0327" fullinertia="0.00584 0.0058 0.00103 8.72E-05 -0.000289 0.000808" />
          <geom name="RL_thigh_collision_0" pos="0 0 -0.1065" euler="0 1.5707963267948966 0" group="1" rgba="0.58 0.63 0.70 1" type="box" size="0.095 0.016 0.020" />
          <body name="RL_calf" pos="0 0 -0.213">
            <joint name="RL_calf_joint" type="hinge" axis="0 1 0" range="-2.7227 -0.83776" armature="0.01" />
            <inertial mass="0.154" pos="0.00548 -0.000975 -0.115" fullinertia="0.00108 0.0011 3.29E-05 3.4E-07 1.72E-05 8.28E-06" />
            <geom name="RL_calf_collision_0" pos="0.01 0 -0.06" euler="0 -0.2 0" group="1" rgba="0.45 0.50 0.56 1" type="box" size="0.014 0.014 0.065" />
            <geom name="RL_calflower_collision_0" pos="0.020 0 -0.148" euler="0 0.05 0" type="box" size="0.012 0.012 0.035" group="1" rgba="0.45 0.50 0.56 1" />
            <geom name="RL_calflower1_collision_0" pos="0.008013 0 -0.187450" euler="0 0.53 0" type="box" size="0.0155 0.0155 0.015" group="1" rgba="0.45 0.50 0.56 1" />
            <body name="RL_foot_motor" pos="0 0.01 -0.2264">
              <inertial mass="0.646" pos="0 0 0" fullinertia="0.001 0.0016 0.001 0 0 0" />
            </body>
            <body name="RL_foot" pos="0 0 -0.2264">
              <joint name="RL_wheel_joint" type="hinge" axis="0 1 0" armature="0.01" />
              <inertial mass="0.5205" pos="0 0.06 0" fullinertia="0.0007 0.0012 0.0007 0 0 0" />
              <geom name="RL_foot_collision_0" pos="0 0.048 0" euler="1.5707963267948966 0 0" group="1" rgba="0.14 0.15 0.17 1" type="cylinder" size="0.086 0.0225" />
              <geom name="RL_spoke" pos="0 0.072 0" type="box" size="0.058 0.003 0.010" contype="0" conaffinity="0" group="1" rgba="0.88 0.62 0.16 1" />
            </body>
          </body>
        </body>
      </body>

      <body name="RR_hip" pos="-0.1934 -0.0465 0">
        <joint name="RR_hip_joint" type="hinge" axis="1 0 0" range="-1.0472 1.0472" armature="0.01" />
        <inertial mass="0.678" pos="0.0054 -0.00194 -0.000105" fullinertia="0.00048 0.000884 0.000596 -3.01E-06 -1.11E-06 1.42E-06" />
        <geom name="RR_hip_collision_0" pos="0 -0.08 0" euler="1.5707963267948966 0 0" group="1" rgba="0.35 0.40 0.46 1" type="sphere" size="0.046" />
        <body name="RR_thigh" pos="0 -0.0955 0">
          <joint name="RR_thigh_joint" type="hinge" axis="0 1 0" range="-0.5236 4.5379" armature="0.01" />
          <inertial mass="1.152" pos="-0.00374 0.0223 -0.0327" fullinertia="0.00584 0.0058 0.00103 -8.72E-05 -0.000289 -0.000808" />
          <geom name="RR_thigh_collision_0" pos="0 0 -0.1065" euler="0 1.5707963267948966 0" group="1" rgba="0.58 0.63 0.70 1" type="box" size="0.095 0.016 0.020" />
          <body name="RR_calf" pos="0 0 -0.213">
            <joint name="RR_calf_joint" type="hinge" axis="0 1 0" range="-2.7227 -0.83776" armature="0.01" />
            <inertial mass="0.154" pos="0.00548 0.000975 -0.115" fullinertia="0.00108 0.0011 3.29E-05 -3.4E-07 1.72E-05 -8.28E-06" />
            <geom name="RR_calf_collision_0" pos="0.01 0 -0.06" euler="0 -0.2 0" group="1" rgba="0.45 0.50 0.56 1" type="box" size="0.014 0.014 0.065" />
            <geom name="RR_calflower_collision_0" pos="0.020 0 -0.148" euler="0 0.05 0" type="box" size="0.012 0.012 0.035" group="1" rgba="0.45 0.50 0.56 1" />
            <geom name="RR_calflower1_collision_0" pos="0.008013 0 -0.187450" euler="0 0.53 0" type="box" size="0.0155 0.0155 0.015" group="1" rgba="0.45 0.50 0.56 1" />
            <body name="RR_foot_motor" pos="0 -0.01 -0.2264">
              <inertial mass="0.646" pos="0 0 0" fullinertia="0.001 0.0016 0.001 0 0 0" />
            </body>
            <body name="RR_foot" pos="0 0 -0.2264">
              <joint name="RR_wheel_joint" type="hinge" axis="0 1 0" armature="0.01" />
              <inertial mass="0.5205" pos="0 -0.06 0" fullinertia="0.0007 0.0012 0.0007 0 0 0" />
              <geom name="RR_foot_collision_0" pos="0 -0.048 0" euler="1.5707963267948966 0 0" group="1" rgba="0.14 0.15 0.17 1" type="cylinder" size="0.086 0.0225" />
              <geom name="RR_spoke" pos="0 -0.072 0" type="box" size="0.058 0.003 0.010" contype="0" conaffinity="0" group="1" rgba="0.88 0.62 0.16 1" />
            </body>
          </body>
        </body>
      </body>
    </body>
"""

_ACTUATOR_XML = """
  <actuator>
    <motor name="FR_hip" joint="FR_hip_joint" ctrlrange="-23.5 23.5" />
    <motor name="FR_thigh" joint="FR_thigh_joint" ctrlrange="-23.5 23.5" />
    <motor name="FR_calf" joint="FR_calf_joint" ctrlrange="-35 35" />
    <motor name="FL_hip" joint="FL_hip_joint" ctrlrange="-23.5 23.5" />
    <motor name="FL_thigh" joint="FL_thigh_joint" ctrlrange="-23.5 23.5" />
    <motor name="FL_calf" joint="FL_calf_joint" ctrlrange="-35 35" />
    <motor name="RR_hip" joint="RR_hip_joint" ctrlrange="-23.5 23.5" />
    <motor name="RR_thigh" joint="RR_thigh_joint" ctrlrange="-23.5 23.5" />
    <motor name="RR_calf" joint="RR_calf_joint" ctrlrange="-35 35" />
    <motor name="RL_hip" joint="RL_hip_joint" ctrlrange="-23.5 23.5" />
    <motor name="RL_thigh" joint="RL_thigh_joint" ctrlrange="-23.5 23.5" />
    <motor name="RL_calf" joint="RL_calf_joint" ctrlrange="-35 35" />
    <motor name="FR_wheel" joint="FR_wheel_joint" ctrlrange="-23.5 23.5" />
    <motor name="FL_wheel" joint="FL_wheel_joint" ctrlrange="-23.5 23.5" />
    <motor name="RR_wheel" joint="RR_wheel_joint" ctrlrange="-23.5 23.5" />
    <motor name="RL_wheel" joint="RL_wheel_joint" ctrlrange="-23.5 23.5" />
  </actuator>
"""

SUPPORTED_SIM2SIM_TERRAINS = (
    "flat",
    "gap",
    "high_platform",
    "low_pass",
    "double_bridge",
    "bar",
    "boxes",
    "stairs_up",
    "stairs_down",
    "slope_up",
    "slope_down",
    "obstacle_field",
    "slanted_landing",
    "stepping_stones",
)


def _slab(name: str, a: float, b: float, z_top: float, z_base: float = -1.3, y: float = 0.0, width: float = 12.0,
          rgba: str = "0.26 0.36 0.46 1") -> str:
    hx = 0.5 * (b - a)
    hy = 0.5 * width
    hz = 0.5 * (z_top - z_base)
    cx = 0.5 * (a + b)
    cy = y
    cz = 0.5 * (z_top + z_base)
    return (
        f'    <geom name="{name}" type="box" pos="{cx:.4f} {cy:.4f} {cz:.4f}" '
        f'size="{hx:.4f} {hy:.4f} {hz:.4f}" material="mat_grid" group="0" rgba="{rgba}" />'
    )


def build_sim2sim_scene(
    terrain: str = "flat",
    level: int = 3,
    *,
    flat_distance: float | None = None,
    goal_y: float = 0.0,
    spawn_yaw: float = 0.0,
    friction: float = 0.80,
    indoor_enclosure: bool = True,
    seed: int = 42,
) -> tuple[str, np.ndarray, tuple[float, float, float]]:
    """Build a self-contained MuJoCo XML scene + ordered 3D waypoints + (spawn_x, spawn_y, spawn_yaw).

    All terrain geoms belong to group 0 so `mj_multiRay` with `geomgroup=[1,0,0,0,0,0]`
    hits strictly the environment geometry and never the robot's group-3 body geoms.
    """
    if terrain not in SUPPORTED_SIM2SIM_TERRAINS:
        raise ValueError(f"Unsupported Sim2Sim terrain {terrain!r}; valid: {SUPPORTED_SIM2SIM_TERRAINS}")
    lv = max(0, min(5, int(level)))
    rng = np.random.default_rng([seed, lv])

    spawn_x, spawn_y, spawn_z_ground = 1.5, 0.0, 0.0
    geoms: list[str] = []
    waypoints: list[list[float]] = []

    if terrain == "flat":
        dist = float(flat_distance) if flat_distance is not None else [1.5, 3.0, 4.5, 6.0, 8.0, 10.0][lv]
        geoms.append(_slab("floor", -8.0, 26.0, 0.0))
        waypoints.append([spawn_x + dist, float(goal_y), 0.0])

    elif terrain == "gap":
        w = [0.05, 0.10, 0.15, 0.25, 0.35, 0.50][lv]
        a = 5.0
        b = a + w
        geoms.append(_slab("bank_near", -8.0, a, 0.0))
        geoms.append(_slab("pit_floor", a, b, -1.0, -1.4, rgba="0.14 0.18 0.24 1"))
        geoms.append(_slab("bank_far", b, 26.0, 0.0))
        waypoints.append([b + 1.8, float(goal_y), 0.0])

    elif terrain == "high_platform":
        h = [0.05, 0.15, 0.25, 0.40, 0.60, 0.80][lv]
        a, b = 4.0, 6.0
        geoms.append(_slab("ground_near", -8.0, a, 0.0))
        geoms.append(_slab("platform", a, b, h, rgba="0.30 0.42 0.54 1"))
        geoms.append(_slab("ground_far", b, 26.0, 0.0))
        waypoints.append([a + 1.0, 0.0, h])
        waypoints.append([a + 4.0, float(goal_y), 0.0])

    elif terrain == "low_pass":
        clr = [0.60, 0.55, 0.50, 0.45, 0.40, 0.35][lv]
        a, b = 4.0, 6.4
        geoms.append(_slab("floor", -2.0, 16.0, 0.0))
        geoms.append(_slab("ceiling_bar", a, b, clr + 0.18, clr, width=3.2, rgba="0.34 0.45 0.56 1"))
        geoms.append(_slab("wall_L", a, b, clr + 0.18, 0.0, y=1.5, width=0.2))
        geoms.append(_slab("wall_R", a, b, clr + 0.18, 0.0, y=-1.5, width=0.2))
        waypoints.append([0.5 * (a + b), 0.0, 0.0])
        waypoints.append([b + 1.8, float(goal_y), 0.0])

    elif terrain == "double_bridge":
        bw = [0.30, 0.26, 0.22, 0.19, 0.16, 0.14][lv]
        span = [1.5, 2.0, 2.5, 3.0, 3.5, 4.0][lv]
        spacing = 0.387
        a = 2.6
        b = a + span
        geoms.append(_slab("bank_near", -2.0, a, 0.0))
        geoms.append(_slab("pit_floor", a, b, -0.8, -1.3, rgba="0.14 0.18 0.24 1"))
        geoms.append(_slab("bank_far", b, 16.0, 0.0))
        for idx, sign in enumerate((-1.0, 1.0)):
            geoms.append(_slab(f"beam_{idx}", a, b, 0.0, -0.18, y=sign * spacing * 0.5, width=bw, rgba="0.32 0.44 0.56 1"))
        waypoints.append([b + 1.0, 0.0, 0.0])

    elif terrain == "bar":
        bh = [0.04, 0.08, 0.12, 0.16, 0.20, 0.24][lv]
        geoms.append(_slab("floor", -2.0, 16.0, 0.0))
        geoms.append(_slab("hurdle", 4.0, 4.02, bh, 0.0, rgba="0.35 0.47 0.58 1"))
        waypoints.append([5.5, float(goal_y), 0.0])

    elif terrain == "boxes":
        hmax = [0.05, 0.08, 0.11, 0.14, 0.17, 0.20][lv]
        geoms.append(_slab("floor", -2.0, 16.0, 0.0))
        idx = 0
        for ix in range(6):
            for iy in range(-3, 3):
                bh = float(rng.uniform(0.02, hmax))
                x0 = 3.8 + ix * 0.5
                y0 = iy * 0.5 + 0.25
                geoms.append(_slab(f"box_{idx}", x0, x0 + 0.5, bh, 0.0, y=y0, width=0.5, rgba="0.30 0.41 0.52 1"))
                idx += 1
        waypoints.append([8.2, float(goal_y), 0.0])

    elif terrain in ("stairs_up", "stairs_down"):
        sh = [0.05, 0.08, 0.11, 0.14, 0.17, 0.20][lv]
        tread = 0.30
        a = 4.0
        if terrain == "stairs_up":
            geoms.append(_slab("ground_near", -2.0, a, 0.0))
            for s in range(5):
                geoms.append(_slab(f"step_{s}", a + s * tread, a + (s + 1) * tread, (s + 1) * sh, rgba="0.31 0.43 0.54 1"))
            top_z = 5 * sh
            geoms.append(_slab("top_deck", a + 5 * tread, 14.0, top_z))
            waypoints.append([a + 5 * tread + 1.8, float(goal_y), top_z])
        else:
            top_z = 5 * sh
            spawn_z_ground = top_z
            geoms.append(_slab("top_deck", -2.0, a, top_z))
            for s in range(5):
                geoms.append(_slab(f"step_{s}", a + s * tread, a + (s + 1) * tread, (4 - s) * sh, rgba="0.31 0.43 0.54 1"))
            geoms.append(_slab("ground_far", a + 5 * tread, 14.0, 0.0))
            waypoints.append([a + 5 * tread + 1.8, float(goal_y), 0.0])

    elif terrain in ("slope_up", "slope_down"):
        deg = [5.0, 10.0, 15.0, 20.0, 25.0, 30.0][lv]
        rad = math.radians(deg)
        run_len = 2.0
        rise = run_len * math.tan(rad)
        slab_len = run_len / math.cos(rad)
        thick = 0.30
        a = 4.0
        cx = a + 0.5 * run_len
        if terrain == "slope_up":
            geoms.append(_slab("ground_near", -2.0, a + 0.08, 0.0))
            cz = 0.5 * rise - 0.5 * thick * math.cos(rad)
            geoms.append(
                f'    <geom name="ramp" type="box" pos="{cx:.4f} 0 {cz:.4f}" euler="0 {-rad:.5f} 0" '
                f'size="{0.5*slab_len:.4f} 3.0 {0.5*thick:.4f}" group="0" rgba="0.31 0.43 0.54 1" />'
            )
            geoms.append(_slab("top_deck", a + run_len - 0.05, 14.0, rise))
            waypoints.append([a + run_len + 1.8, float(goal_y), rise])
        else:
            spawn_z_ground = rise
            geoms.append(_slab("top_deck", -2.0, a + 0.05, rise))
            cz = 0.5 * rise - 0.5 * thick * math.cos(rad)
            geoms.append(
                f'    <geom name="ramp" type="box" pos="{cx:.4f} 0 {cz:.4f}" euler="0 {rad:.5f} 0" '
                f'size="{0.5*slab_len:.4f} 3.0 {0.5*thick:.4f}" group="0" rgba="0.31 0.43 0.54 1" />'
            )
            geoms.append(_slab("ground_far", a + run_len - 0.08, 16.0, 0.0))
            waypoints.append([a + run_len + 2.6, float(goal_y), 0.0])

    elif terrain == "obstacle_field":
        n_pillars = [12, 18, 24, 30, 36, 44][lv]
        corr_w = [1.45, 1.35, 1.25, 1.16, 1.08, 1.02][lv]
        geoms.append(_slab("floor", -2.0, 16.0, 0.0))
        placed = []
        p_idx = 0
        attempts = 0
        while p_idx < n_pillars and attempts < 800:
            attempts += 1
            px = float(rng.uniform(3.4, 8.6))
            py = float(rng.uniform(-1.6, 1.6))
            # Leave a winding feasible corridor around y = 0.35 * sin(px)
            center_y = 0.35 * math.sin(0.9 * px)
            if abs(py - center_y) < 0.5 * corr_w:
                continue
            if any(math.hypot(px - ox, py - oy) < 0.42 for ox, oy in placed):
                continue
            placed.append((px, py))
            r = float(rng.uniform(0.08, 0.14))
            geoms.append(
                f'    <geom name="pillar_{p_idx}" type="cylinder" pos="{px:.4f} {py:.4f} 0.9" '
                f'size="{r:.4f} 0.9" group="0" rgba="0.24 0.34 0.44 1" />'
            )
            p_idx += 1
        waypoints.append([9.8, float(goal_y), 0.0])

    elif terrain == "slanted_landing":
        gw = [0.08, 0.12, 0.18, 0.24, 0.30, 0.36][lv]
        tilt = math.radians([2.0, 4.0, 6.0, 8.0, 10.0, 12.0][lv])
        a = 4.6
        b = a + gw
        c = b + 1.6
        d = c + gw
        geoms.append(_slab("bank_near", -2.0, a, 0.0))
        geoms.append(_slab("pit_all", a, d, -0.9, -1.3, rgba="0.14 0.18 0.24 1"))
        geoms.append(
            f'    <geom name="slanted_pad" type="box" pos="{0.5*(b+c):.4f} 0 -0.15" euler="{tilt:.5f} 0 0" '
            f'size="0.80 1.40 0.15" group="0" rgba="0.32 0.44 0.56 1" />'
        )
        geoms.append(_slab("bank_far", d, 16.0, 0.0))
        waypoints.append([0.5 * (b + c), 0.0, 0.0])
        waypoints.append([d + 1.6, float(goal_y), 0.0])

    elif terrain == "stepping_stones":
        n_stones = [3, 3, 3, 4, 4, 4][lv]
        gap_w = [0.14, 0.20, 0.26, 0.32, 0.38, 0.44][lv]
        side = [1.12, 1.04, 0.98, 0.92, 0.86, 0.80][lv]
        # Match configs/planner/terrains/stepping_stones.yaml offsets: [0.18, 0.24, 0.29, 0.34, 0.39, 0.44]
        stagger = [0.18, 0.24, 0.29, 0.34, 0.39, 0.44][lv]
        a = 4.0
        cur_x = a + gap_w
        stones = []
        for i in range(n_stones):
            sy = (1 if i % 2 == 0 else -1) * stagger
            stones.append((cur_x, cur_x + side, sy))
            cur_x += side + gap_w
        b = cur_x
        geoms.append(_slab("bank_near", -8.0, a, 0.0))
        geoms.append(_slab("pit_all", a, b, -1.0, -1.4, rgba="0.14 0.18 0.24 1"))
        for i, (x0, x1, sy) in enumerate(stones):
            geoms.append(_slab(f"stone_{i}", x0, x1, 0.0, -1.0, y=sy, width=side, rgba="0.32 0.44 0.56 1"))
            waypoints.append([0.5 * (x0 + x1), sy, 0.0])
        geoms.append(_slab("bank_far", b, 26.0, 0.0))
        waypoints.append([b + 1.0, float(goal_y), 0.0])

    if indoor_enclosure:
        # Physical 4.5 m indoor lab ceiling & 26 m distant perimeter walls:
        # contype=2/conaffinity=2 never collides with robot/terrain (contype=1/conaffinity=1),
        # while remaining raycastable by mj_multiRay (group=0) for genuine 4..26 m indoor Mid-360 returns.
        geoms.extend([
            '    <geom name="lab_ceiling" type="box" pos="7.0 0.0 3.9" size="12.5 7.5 0.1" contype="0" conaffinity="0" group="0" rgba="0.14 0.17 0.22 1.0" />',
            '    <geom name="lab_wall_front" type="box" pos="19.4 0.0 1.9" size="0.1 7.5 2.5" contype="0" conaffinity="0" group="0" rgba="0.14 0.17 0.22 1.0" />',
            '    <geom name="lab_wall_back" type="box" pos="-5.4 0.0 1.9" size="0.1 7.5 2.5" contype="0" conaffinity="0" group="0" rgba="0.14 0.17 0.22 1.0" />',
            '    <geom name="lab_wall_left" type="box" pos="7.0 7.4 1.9" size="12.5 0.1 2.5" contype="0" conaffinity="0" group="0" rgba="0.14 0.17 0.22 1.0" />',
            '    <geom name="lab_wall_right" type="box" pos="7.0 -7.4 1.9" size="12.5 0.1 2.5" contype="0" conaffinity="0" group="0" rgba="0.14 0.17 0.22 1.0" />',
        ])

    qw = math.cos(0.5 * spawn_yaw)
    qz = math.sin(0.5 * spawn_yaw)
    robot_xml = _ROBOT_BODY_XML.format(
        spawn_x=f"{spawn_x:.4f}",
        spawn_y=f"{spawn_y:.4f}",
        spawn_z=f"{spawn_z_ground + 0.44:.4f}",
        spawn_qw=f"{qw:.6f}",
        spawn_qz=f"{qz:.6f}",
    )
    wp_arr = np.asarray(waypoints, dtype=np.float32)
    g0 = wp_arr[0]
    scene_xml = f"""<mujoco model="Go2W Onboard Deployment Sim2Sim ({terrain} L{lv})">
  <compiler angle="radian" autolimits="true" />
  <visual>
    <global offwidth="960" offheight="544" />
    <headlight ambient="0.46 0.49 0.54" diffuse="0.72 0.74 0.78" specular="0.18 0.18 0.18" />
  </visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.14 0.18 0.25" rgb2="0.06 0.08 0.12" width="256" height="256" />
    <texture name="tex_grid" type="2d" builtin="checker" rgb1="0.88 0.90 0.94" rgb2="0.72 0.76 0.82" width="256" height="256" />
    <material name="mat_grid" texture="tex_grid" texrepeat="2 2" texuniform="true" reflectance="0.04" />
  </asset>
  <option timestep="0.005" integrator="implicitfast" cone="elliptic" iterations="80">
    <flag nativeccd="enable" />
  </option>
  <default>
    <joint damping="0" frictionloss="0" />
    <geom friction="{friction:.3f} 0.02 0.01" condim="3" solref="0.01 1" />
  </default>
  <worldbody>
    <light pos="6 0 8" dir="0 0 -1" directional="true" />
    <body name="goal_marker" mocap="true" pos="{g0[0]:.4f} {g0[1]:.4f} {g0[2] + 0.18:.4f}">
      <geom name="goal_sphere" type="sphere" size="0.12" density="0" contype="0" conaffinity="0" group="2" rgba="0.12 0.88 0.48 0.90" />
    </body>
{chr(10).join(geoms)}
{robot_xml}
  </worldbody>
{_ACTUATOR_XML}
</mujoco>
"""
    return scene_xml, wp_arr, (spawn_x, spawn_y, spawn_yaw)
