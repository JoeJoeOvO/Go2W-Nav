"""Simulated Livox Mid-360 (`mj_multiRay`) + C++ `Recorder`-identical onboard OCC & ROW stream."""
from __future__ import annotations

from collections import deque
import math
import numpy as np

from control.stream import has_current_returns
from perception.frames import MS, ROW, validate


def _quat_to_rot(quat_wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = quat_wxyz
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def _rot_y(angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _blocked_body_ray(dirs_b: np.ndarray) -> np.ndarray:
    """Exact vectorized self-occlusion AABB check matching `Recorder::blocked` in `recorder.hpp`."""
    low = np.array([-0.26, -0.17, -0.14], dtype=np.float64)
    high = np.array([0.24, 0.17, 0.07], dtype=np.float64)
    sensor = np.array([0.29, 0.0, 0.09], dtype=np.float64)
    v = np.where(np.abs(dirs_b) < 1e-8, np.where(dirs_b < 0, -1e-8, 1e-8), dirs_b)
    t1 = (low - sensor) / v
    t2 = (high - sensor) / v
    a = np.maximum.reduce(np.minimum(t1, t2), axis=-1)
    b = np.minimum.reduce(np.maximum(t1, t2), axis=-1)
    return (b >= a) & (b > 0.0)


class OnboardMid360Emulator:
    """Emulates 10 Hz Mid-360 + FAST-LIO + C++ `Recorder` (`0/1/2/3` packed OCC & 2-slot `ROW` ring)."""

    BINS = 32 * 120

    def __init__(
        self,
        plant,
        *,
        pointcloud_dr: bool = False,
        scan_delay_ms: tuple[int, int] = (0, 0),
        seed: int = 42,
    ):
        self.plant = plant
        self.pointcloud_dr = bool(pointcloud_dr)
        self.scan_delay_ms = (int(scan_delay_ms[0]), int(scan_delay_ms[1]))
        self.rng = np.random.default_rng(seed)

        self.mount = _rot_y(math.pi / 4.0)
        self.lever_b = np.array([0.29, 0.0, 0.09], dtype=np.float64)
        if self.pointcloud_dr:
            self.lever_b = self.lever_b + self.rng.normal(0.0, 0.012, size=3)
            dr_pitch = float(self.rng.normal(0.0, math.radians(1.5)))
            self.mount = _rot_y(math.pi / 4.0 + dr_pitch)

        # Precompute 32 x 120 unit ray directions in body frame matching Recorder::open
        idx = np.arange(self.BINS, dtype=np.float64)
        az = (idx % 120) * (math.pi / 60.0)
        el = (-7.0 + np.floor(idx / 120.0) * (59.0 / 31.0)) * (math.pi / 180.0)
        dirs_lidar = np.stack((np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)), axis=-1)
        self.dirs_b = (self.mount @ dirs_lidar.T).T.copy()
        self.self_mask = _blocked_body_ray(self.dirs_b)

        self.sample_mask = np.zeros(self.BINS, dtype=bool)
        for i in range(1024):
            self.sample_mask[i * (self.BINS - 1) // 1023] = True

        self._carve_steps = np.arange(132, dtype=np.float64) * 0.05  # 0.00 .. 6.55 m
        self._geomgroup = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
        self._geomid_buf = np.full(self.BINS, -1, dtype=np.int32)
        self._dist_buf = np.full(self.BINS, -1.0, dtype=np.float64)

        self.keyframes: deque[tuple[int, np.ndarray, np.ndarray]] = deque()
        self.rows = np.zeros(2, dtype=ROW)
        self._pairs: deque[tuple[int, np.ndarray]] = deque(maxlen=8)
        self._pending: deque[tuple[int, np.ndarray]] = deque()
        self.odom_pos_drift = np.zeros(3, dtype=np.float64)
        self.odom_yaw_drift = 0.0
        self.scan_count = 0
        self._next_scan_ns = 0

    def bootstrap_two_scans(self, step_hold_5ms=None) -> None:
        """Capture two initial 10 Hz scans across two real 100 ms-separated physical timestamps."""
        self.keyframes.clear()
        self._pending.clear()
        self._pairs.clear()
        t0 = int(self.plant.mono_ns)
        r0 = self._capture_row(
            scan_start_ns=t0 - int(100 * MS),
            stamp_ns=t0,
            arrival_ns=t0 - 2000,
            begin_ns=t0 - 1000,
            done_ns=t0,
        )
        if not has_current_returns(r0):
            raise ValueError("missing current returns")
        if step_hold_5ms is not None:
            for _ in range(20):
                step_hold_5ms()
        else:
            # Advance plant clock by 100 ms under passive damping if no custom hold callback supplied
            passive = (np.zeros(16), np.zeros(16), np.zeros(16), np.full(16, 3.0))
            for _ in range(20):
                self.plant.step_physics_5ms(*passive)
        t1 = int(self.plant.mono_ns)
        r1 = self._capture_row(
            scan_start_ns=t1 - int(100 * MS),
            stamp_ns=t1,
            arrival_ns=t1 - 2000,
            begin_ns=t1 - 1000,
            done_ns=t1,
        )
        if not has_current_returns(r1):
            raise ValueError("missing current returns")
        self.rows[0] = r0
        self.rows[1] = r1
        validate(self.rows)
        self._pairs.append((int(r1["done"]), self.rows.copy()))
        self._next_scan_ns = t1 + int(100 * MS)
        # When scan delay testing is enabled, advance the physical clock by 35 ms after scan 1 while keeping
        # the 10 Hz scan period strictly 100 ms, so decision ticks sample continuous non-quantized ages (35..165 ms).
        if self.scan_delay_ms[1] > 0:
            if step_hold_5ms is not None:
                for _ in range(7):
                    step_hold_5ms()
            else:
                passive = (np.zeros(16), np.zeros(16), np.zeros(16), np.full(16, 3.0))
                for _ in range(7):
                    self.plant.step_physics_5ms(*passive)

    def _noisy_odom_pose(self, true_pose: np.ndarray) -> np.ndarray:
        if not self.pointcloud_dr:
            return true_pose.copy()
        rho = 0.7
        s = math.sqrt(1.0 - rho * rho)
        self.odom_pos_drift = rho * self.odom_pos_drift + s * self.rng.normal(0.0, 0.008, size=3)
        self.odom_yaw_drift = rho * self.odom_yaw_drift + float(s * self.rng.normal(0.0, math.radians(1.2)))
        pose = true_pose.copy()
        pose[:3] += self.odom_pos_drift
        w, x, y, z = pose[3:]
        # Multiply small yaw drift around Z
        ch, sh = math.cos(0.5 * self.odom_yaw_drift), math.sin(0.5 * self.odom_yaw_drift)
        nw = ch * w - sh * z
        nx = ch * x - sh * y
        ny = ch * y + sh * x
        nz = ch * z + sh * w
        q = np.array([nw, nx, ny, nz], dtype=np.float64)
        pose[3:] = q / max(1e-12, np.linalg.norm(q))
        return pose

    def _capture_row(
        self,
        *,
        scan_start_ns: int,
        stamp_ns: int,
        arrival_ns: int,
        begin_ns: int | None = None,
        done_ns: int | None = None,
    ) -> np.ndarray:
        if begin_ns is None:
            begin_ns = arrival_ns
        if done_ns is None:
            done_ns = begin_ns
        true_pose = self.plant.root_pose_w()
        rot_wb_true = _quat_to_rot(true_pose[3:])
        origin_w_true = true_pose[:3] + rot_wb_true @ self.lever_b
        dirs_w_true = (rot_wb_true @ self.dirs_b.T).T.copy()

        self._geomid_buf.fill(-1)
        self._dist_buf.fill(-1.0)
        try:
            self.plant._mj.mj_multiRay(
                self.plant.model,
                self.plant.data,
                origin_w_true,
                dirs_w_true.reshape(-1),
                self._geomgroup,
                1,
                -1,
                self._geomid_buf,
                self._dist_buf,
                self.BINS,
                30.0,
            )
        except TypeError:
            # MuJoCo >= 3.5 added an optional `normal` output buffer before `nray`.
            self.plant._mj.mj_multiRay(
                self.plant.model,
                self.plant.data,
                origin_w_true,
                dirs_w_true.reshape(-1),
                self._geomgroup,
                True,
                -1,
                self._geomid_buf,
                self._dist_buf,
                None,
                self.BINS,
                30.0,
            )
        # Strict Mid-360 + Recorder semantics (NOTE: MuJoCo 3.4 `mj_multiRay` cutoff is broadphase-only
        # and can return intersections > 30.0 m on large slabs, so explicitly reject `>= 30.0` as out-of-range):
        # - dist < 0 or dist >= 30.0 produces NO lidar point -> +inf -> unknown (00), zero carving!
        # - 8.0 <= dist < 30.0 (real distant surface return) carves [0, 8.0) free space (01) without placing a wall (11)!
        # - 0.10 <= dist < 8.0 carves free space (01) and places a current occupied return (11)!
        ranges = np.where((self._dist_buf < 0.0) | (self._dist_buf >= 30.0), np.inf, self._dist_buf)
        ranges[self.self_mask | (ranges < 0.10)] = np.inf

        if self.pointcloud_dr:
            finite = np.isfinite(ranges)
            noise = self.rng.normal(0.0, 0.010, size=self.BINS)
            ranges = np.where(finite, np.maximum(0.10, ranges + noise), ranges)
            ranges = np.where(ranges >= 30.0, np.inf, ranges)
            drop = self.rng.random(self.BINS) < 0.12
            ranges = np.where(drop, np.inf, ranges)

        odom_pose = self._noisy_odom_pose(true_pose)
        rot_wb = _quat_to_rot(odom_pose[3:])
        root_w = odom_pose[:3]
        origin_w = root_w + rot_wb @ self.lever_b
        dirs_w = (rot_wb @ self.dirs_b.T).T

        yaw = math.atan2(rot_wb[1, 0], rot_wb[0, 0])
        cy, sy = math.cos(-yaw), math.sin(-yaw)
        rot_local = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

        valid_ray = np.isfinite(ranges) & (~self.self_mask) & (ranges >= 0.10)
        near_hit = valid_ray & (ranges < 8.0)
        ray_count = int(valid_ray.sum())

        hits_w = origin_w[None, :] + dirs_w * np.where(near_hit, ranges, 0.0)[:, None]

        need_key = (
            len(self.keyframes) == 0
            or (stamp_ns - self.keyframes[-1][0] >= 199_999_000)
            or (np.linalg.norm(root_w - self.keyframes[-1][1]) >= 0.20)
        )
        if need_key:
            kf_mask = near_hit & self.sample_mask
            self.keyframes.append((stamp_ns, root_w.copy(), hits_w[kf_mask].copy()))
        while len(self.keyframes) > 10 or (len(self.keyframes) > 0 and stamp_ns - self.keyframes[0][0] > 2_200_000_000):
            self.keyframes.popleft()

        grid = np.zeros((18, 32, 48), dtype=np.uint8)

        # 1. Free-space carving (value 1) up to min(range, 8.0) for all valid rays (including >=8 m open rays!)
        valid_idx = np.flatnonzero(valid_ray)
        if len(valid_idx) > 0:
            o_loc = rot_local @ (origin_w - root_w)
            d_loc = (rot_local @ dirs_w[valid_idx].T).T  # (V, 3)
            carve_lim = np.minimum(ranges[valid_idx], 8.0)  # (V,)
            pts = o_loc[None, None, :] + d_loc[:, None, :] * self._carve_steps[None, :, None]  # (V, 132, 3)
            ix = np.floor((pts[..., 0] + 1.2) * 10.0).astype(np.int32)
            iy = np.floor((pts[..., 1] + 1.6) * 10.0).astype(np.int32)
            iz = np.floor((pts[..., 2] + 0.8) * 10.0).astype(np.int32)
            in_box = (ix >= 0) & (ix < 48) & (iy >= 0) & (iy < 32) & (iz >= 0) & (iz < 18)
            # Match recorder.hpp `if (k < 0) break`: stop along each ray at first out-of-box step
            still_inside = np.minimum.accumulate(in_box.astype(np.int8), axis=1).astype(bool)
            active = still_inside & (self._carve_steps[None, :] < carve_lim[:, None])
            grid[iz[active], iy[active], ix[active]] = 1

        # 2. Historical keyframe hits (value 2 where grid < 2)
        if len(self.keyframes) > 0:
            all_kf = [pts for _, _, pts in self.keyframes if len(pts) > 0]
            if all_kf:
                kf_w = np.concatenate(all_kf, axis=0)
                kf_loc = (rot_local @ (kf_w - root_w).T).T
                kx = np.floor((kf_loc[:, 0] + 1.2) * 10.0).astype(np.int32)
                ky = np.floor((kf_loc[:, 1] + 1.6) * 10.0).astype(np.int32)
                kz = np.floor((kf_loc[:, 2] + 0.8) * 10.0).astype(np.int32)
                ok = (kx >= 0) & (kx < 48) & (ky >= 0) & (ky < 32) & (kz >= 0) & (kz < 18)
                kx, ky, kz = kx[ok], ky[ok], kz[ok]
                grid[kz, ky, kx] = np.maximum(grid[kz, ky, kx], np.uint8(2))

        # 3. Current-frame hits < 8.0 m (value 3)
        near_idx = np.flatnonzero(near_hit)
        if len(near_idx) > 0:
            cur_loc = (rot_local @ (hits_w[near_idx] - root_w).T).T
            cx = np.floor((cur_loc[:, 0] + 1.2) * 10.0).astype(np.int32)
            cy_i = np.floor((cur_loc[:, 1] + 1.6) * 10.0).astype(np.int32)
            cz = np.floor((cur_loc[:, 2] + 0.8) * 10.0).astype(np.int32)
            ok = (cx >= 0) & (cx < 48) & (cy_i >= 0) & (cy_i < 32) & (cz >= 0) & (cz < 18)
            grid[cz[ok], cy_i[ok], cx[ok]] = 3

        row = np.zeros(1, dtype=ROW)[0]
        row["scan"] = scan_start_ns
        row["stamp"] = stamp_ns
        row["arrival"] = arrival_ns
        row["begin"] = begin_ns
        row["done"] = done_ns
        row["pose"] = odom_pose
        row["rays"] = ray_count
        row["data"] = grid
        self.scan_count += 1
        return row

    def pair_for(self, done_ns: int) -> np.ndarray:
        target = int(done_ns)
        for grid_ns, pair in reversed(self._pairs):
            if grid_ns == target:
                return pair.copy()
        if int(self.rows[-1]["done"]) == target:
            return self.rows.copy()
        raise ValueError("missing scan snapshot for issued token")

    def poll(self) -> bool:
        """Advance 10 Hz scan capture at 5 ms physics resolution and flush scans ready at `plant.mono_ns`."""
        now_ns = int(self.plant.mono_ns)
        if now_ns >= self._next_scan_ns:
            stamp_ns = self._next_scan_ns
            if now_ns - stamp_ns >= int(5 * MS):
                raise RuntimeError(
                    f"lidar.poll() must be triggered on 5 ms physics steps (lag={(now_ns - stamp_ns)/1e6:.2f} ms)"
                )
            scan_start_ns = stamp_ns - int(100 * MS)
            self._next_scan_ns += int(100 * MS)
            lo_ms, hi_ms = self.scan_delay_ms
            delay_ns = int(self.rng.integers(lo_ms, hi_ms + 1) * MS) if hi_ms > 0 else 0
            ready_ns = stamp_ns + delay_ns
            # Match Recorder: `arrival` is scan closure monotonic time, `begin`/`done` reflect LIO/render completion.
            row = self._capture_row(
                scan_start_ns=scan_start_ns,
                stamp_ns=stamp_ns,
                arrival_ns=stamp_ns,
                begin_ns=stamp_ns + max(0, delay_ns // 2),
                done_ns=ready_ns,
            )
            self._pending.append((ready_ns, row))

        published = False
        while self._pending and now_ns >= self._pending[0][0]:
            _, row = self._pending.popleft()
            if not has_current_returns(row):
                raise ValueError("missing current returns")
            self.rows[0] = self.rows[1]
            self.rows[1] = row
            validate(self.rows)
            self._pairs.append((int(row["done"]), self.rows.copy()))
            published = True
        return published
