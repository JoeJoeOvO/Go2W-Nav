"""Go2W MuJoCo XML with shared training-lane geometry."""
from __future__ import annotations

import math
import numpy as np

from .terrain import SUPPORTED_SIM2SIM_TERRAINS as SUPPORTED_SIM2SIM_TERRAINS
from .terrain import TERRAIN_FRICTION, collision_xml, make_route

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

def build_sim2sim_scene(
    terrain: str = "flat", level: int = 3, *, flat_distance: float | None = None,
    goal_y: float = 0., spawn_yaw: float = 0., friction: float = TERRAIN_FRICTION,
    indoor_enclosure: bool = False, seed: int | None = None, variant: int = 0,
    split: str = "train", navigation_seed: int | None = None,
) -> tuple[str, np.ndarray, tuple[float, float, float]]:
    """Return MJCF, ordered physical regions and spawn. seed is the layout seed."""
    route = make_route(terrain, level, flat_distance=flat_distance, goal_y=goal_y, spawn_yaw=spawn_yaw,
                       variant=variant, split=split, map_seed=seed, navigation_seed=navigation_seed)
    return scene_xml_for_route(route, friction, indoor_enclosure), route.waypoints, route.spawn


def scene_xml_for_route(route, friction, indoor_enclosure):
    terrain, lv = route.config.terrain, route.level
    spawn_x, spawn_y, spawn_yaw = route.spawn
    assets, geoms = collision_xml(route.lane)
    if indoor_enclosure:
        # Optional lab returns for the deployment precheck only. No contact.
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
        spawn_x=f"{spawn_x:.12g}",
        spawn_y=f"{spawn_y:.12g}",
        spawn_z="0.44",
        spawn_qw=f"{qw:.12g}",
        spawn_qz=f"{qz:.12g}",
    )
    g0 = route.waypoints[-1]
    scene_xml = f"""<mujoco model="Go2W Onboard Deployment Sim2Sim ({terrain} L{lv})">
  <compiler angle="radian" autolimits="true" />
  <visual>
    <global offwidth="960" offheight="544" />
    <headlight ambient="0.46 0.49 0.54" diffuse="0.72 0.74 0.78" specular="0.18 0.18 0.18" />
  </visual>
  <asset>
    {assets}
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
    return scene_xml
