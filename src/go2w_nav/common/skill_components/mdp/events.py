from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedEnv
    from isaaclab.managers import SceneEntityCfg


def align_actuators_delay(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg | None = None,
) -> None:
    """Align randomized command/sensor delays across all actuator groups after reset."""
    asset_name = "robot" if asset_cfg is None else asset_cfg.name
    asset: Articulation = env.scene[asset_name]

    time_lags = None
    sensor_time_lags = None
    for actuator in asset.actuators.values():
        if not hasattr(actuator, "positions_delay_buffer"):
            continue
        if time_lags is None:
            time_lags = actuator.positions_delay_buffer.time_lags[env_ids].clone()
            if hasattr(actuator, "sensor_pos_delay_buffer"):
                sensor_time_lags = actuator.sensor_pos_delay_buffer.time_lags[env_ids].clone()
            continue
        actuator.positions_delay_buffer.time_lags[env_ids] = time_lags
        actuator.velocities_delay_buffer.time_lags[env_ids] = time_lags
        actuator.efforts_delay_buffer.time_lags[env_ids] = time_lags
        if sensor_time_lags is not None and hasattr(actuator, "sensor_pos_delay_buffer"):
            actuator.sensor_pos_delay_buffer.time_lags[env_ids] = sensor_time_lags
            actuator.sensor_vel_delay_buffer.time_lags[env_ids] = sensor_time_lags
