"""Per-environment delivery of scan and matching capture pose."""

import torch

from .geometry import yaw_from_quat, yaw_rotate
from .randomization import PointCloudDRSpec


def resolve_vision_delay_steps(
    dr: PointCloudDRSpec,
    min_delay_steps: int | None = None,
    max_delay_steps: int | None = None,
    max_allowed: int = 5,
) -> tuple[int, int]:
    """Resolve effective 50 Hz vision latency step range (min, max)."""
    if min_delay_steps is None and max_delay_steps is None:
        lo, hi = dr.vision_delay_steps if dr.enabled else (0, 0)
    else:
        lo = 0 if min_delay_steps is None else int(min_delay_steps)
        hi = lo if max_delay_steps is None else int(max_delay_steps)
    if lo < 0 or hi < lo or hi > max_allowed:
        raise ValueError(f"Vision delay steps ({lo}, {hi}) must satisfy 0 <= min <= max <= {max_allowed}")
    return lo, hi


class VisionLatencyQueue:
    """Per-environment 1-slot delayed OCC/pose delivery queue (50 Hz physics-step ticks).

    When max_delay_steps == 0, every scan is published immediately with zero extra allocation.
    The first scan after any environment reset is always published immediately so the robot
    is never blind on frame 0.
    """

    def __init__(
        self,
        num_envs: int,
        occ_shape: tuple[int, ...],
        device: str | torch.device,
        min_delay_steps: int = 0,
        max_delay_steps: int = 0,
        *,
        track_pose: bool = False,
    ):
        if min_delay_steps < 0 or max_delay_steps < min_delay_steps:
            raise ValueError(f"Invalid vision delay range: ({min_delay_steps}, {max_delay_steps})")
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.min_delay = int(min_delay_steps)
        self.max_delay = int(max_delay_steps)
        self.track_pose = bool(track_pose)

        self.occ = torch.zeros((self.num_envs, *occ_shape), dtype=torch.uint8, device=self.device)
        self.initialized = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.pending_valid = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.pending_ready_tick = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.pending_occ = (
            torch.zeros((self.num_envs, *occ_shape), dtype=torch.uint8, device=self.device)
            if self.max_delay > 0
            else None
        )
        if self.track_pose:
            self.scan_pos_w = torch.zeros(self.num_envs, 3, device=self.device)
            self.scan_quat_w = torch.zeros(self.num_envs, 4, device=self.device)
            self.scan_quat_w[:, 0] = 1.0
            if self.max_delay > 0:
                self.pending_pos_w = torch.zeros(self.num_envs, 3, device=self.device)
                self.pending_quat_w = torch.zeros(self.num_envs, 4, device=self.device)
                self.pending_quat_w[:, 0] = 1.0
            else:
                self.pending_pos_w = None
                self.pending_quat_w = None

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            self.initialized.fill_(False)
            self.pending_valid.fill_(False)
            self.pending_ready_tick.zero_()
            return
        if len(env_ids) == 0:
            return
        self.initialized[env_ids] = False
        self.pending_valid[env_ids] = False
        self.pending_ready_tick[env_ids] = 0

    def flush(self, current_tick: torch.Tensor) -> torch.Tensor:
        """Publish any pending scans whose ready tick has arrived; return bool mask [num_envs]."""
        if self.max_delay == 0 or not self.pending_valid.any():
            return torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        arrived = self.pending_valid & (current_tick >= self.pending_ready_tick)
        if arrived.any():
            ids = arrived.nonzero(as_tuple=False).flatten()
            self.occ[ids] = self.pending_occ[ids]
            if self.track_pose:
                self.scan_pos_w[ids] = self.pending_pos_w[ids]
                self.scan_quat_w[ids] = self.pending_quat_w[ids]
            self.pending_valid[ids] = False
        return arrived

    def push(
        self,
        env_ids: torch.Tensor,
        occ: torch.Tensor,
        current_tick: torch.Tensor,
        *,
        pos_w: torch.Tensor | None = None,
        quat_w: torch.Tensor | None = None,
        immediate: bool = False,
    ) -> torch.Tensor:
        """Enqueue or immediately publish scans for env_ids; return bool mask [len(env_ids)] published now."""
        m = len(env_ids)
        if m == 0:
            return torch.zeros(0, dtype=torch.bool, device=self.device)
        if immediate or self.max_delay == 0:
            self.occ[env_ids] = occ
            if self.track_pose and pos_w is not None and quat_w is not None:
                self.scan_pos_w[env_ids] = pos_w
                self.scan_quat_w[env_ids] = quat_w
            self.pending_valid[env_ids] = False
            self.initialized[env_ids] = True
            return torch.ones(m, dtype=torch.bool, device=self.device)

        delays = torch.randint(self.min_delay, self.max_delay + 1, (m,), device=self.device)
        imm_mask = (~self.initialized[env_ids]) | (delays == 0)
        if imm_mask.any():
            imm_local = imm_mask.nonzero(as_tuple=False).flatten()
            imm_ids = env_ids[imm_local]
            self.occ[imm_ids] = occ[imm_local]
            if self.track_pose and pos_w is not None and quat_w is not None:
                self.scan_pos_w[imm_ids] = pos_w[imm_local]
                self.scan_quat_w[imm_ids] = quat_w[imm_local]
            self.pending_valid[imm_ids] = False
        del_mask = ~imm_mask
        if del_mask.any():
            del_local = del_mask.nonzero(as_tuple=False).flatten()
            del_ids = env_ids[del_local]
            self.pending_occ[del_ids] = occ[del_local]
            if self.track_pose and pos_w is not None and quat_w is not None:
                self.pending_pos_w[del_ids] = pos_w[del_local]
                self.pending_quat_w[del_ids] = quat_w[del_local]
            self.pending_ready_tick[del_ids] = current_tick[del_ids] + delays[del_local]
            self.pending_valid[del_ids] = True
        self.initialized[env_ids] = True
        return imm_mask


def pose_delta(pos, quat, q):
    delta = yaw_rotate(pos - q.scan_pos_w, q.scan_quat_w, inverse=True)
    angle = yaw_from_quat(quat) - yaw_from_quat(q.scan_quat_w)
    return torch.cat((delta, torch.atan2(angle.sin(), angle.cos())[:, None]), -1).clamp(-2.0, 2.0)
