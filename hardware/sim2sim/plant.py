"""200 Hz MuJoCo Go2W hardware plant and UnitreeActuator torque-speed/delay/friction emulator."""
from __future__ import annotations

from collections import deque
import math
import numpy as np

from perception.frames import DTYPE, MS

SDK_JOINT_NAMES = (
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
    "FR_wheel_joint", "FL_wheel_joint", "RR_wheel_joint", "RL_wheel_joint",
)

# Exact UnitreeActuator parameters from src/go2w_nav/common/skill_components/robot.py (in SDK order)
X1_SDK = np.array([15.0, 15.0, 11.0] * 4 + [15.0] * 4, dtype=np.float64)
X2_SDK = np.array([30.0, 30.0, 20.0] * 4 + [30.0] * 4, dtype=np.float64)
Y1_SDK = np.array([21.0, 21.0, 31.5] * 4 + [18.0] * 4, dtype=np.float64)
Y2_SDK = np.array([23.5, 23.5, 35.0] * 4 + [23.5] * 4, dtype=np.float64)
FS_SDK = np.array([0.2, 0.2, 0.3] * 4 + [0.1] * 4, dtype=np.float64)
FD_SDK = np.array([0.02, 0.02, 0.03] * 4 + [0.01] * 4, dtype=np.float64)
VA_SDK = 0.01

FOLDED_Q_SDK = np.array(
    [-0.38, 1.32, -2.58, 0.38, 1.32, -2.58, -0.38, 1.32, -2.58, 0.38, 1.32, -2.58, 0.0, 0.0, 0.0, 0.0],
    dtype=np.float64,
)
STAND_Q_SDK = np.array(
    [0.0, 0.80, -1.50] * 4 + [0.0] * 4,
    dtype=np.float64,
)


def _quat_rot_inv(quat_wxyz: np.ndarray, vec_w: np.ndarray) -> np.ndarray:
    """Rotate world vector into body frame given unit quaternion wxyz."""
    w, x, y, z = quat_wxyz
    # R_WB^T * v
    r00 = 1 - 2 * (y * y + z * z)
    r01 = 2 * (x * y - w * z)
    r02 = 2 * (x * z + w * y)
    r10 = 2 * (x * y + w * z)
    r11 = 1 - 2 * (x * x + z * z)
    r12 = 2 * (y * z - w * x)
    r20 = 2 * (x * z - w * y)
    r21 = 2 * (y * z + w * x)
    r22 = 1 - 2 * (x * x + y * y)
    return np.array([
        r00 * vec_w[0] + r10 * vec_w[1] + r20 * vec_w[2],
        r01 * vec_w[0] + r11 * vec_w[1] + r21 * vec_w[2],
        r02 * vec_w[0] + r12 * vec_w[1] + r22 * vec_w[2],
    ], dtype=np.float64)


class MuJoCoGo2WPlant:
    """Emulates the Go2W low-level servo + 200 Hz physics and emits exact 200-byte DTYPE Feedback."""

    def __init__(
        self,
        xml_string: str,
        *,
        init_pose: str = "standing",
        actuator_delay_ticks: int = 2,
    ):
        import mujoco

        self._mj = mujoco
        self.model = mujoco.MjModel.from_xml_string(xml_string)
        self.data = mujoco.MjData(self.model)
        self.delay_ticks = max(0, min(4, int(actuator_delay_ticks)))

        self._qpos_idx = np.empty(16, dtype=np.int32)
        self._qvel_idx = np.empty(16, dtype=np.int32)
        for i, jname in enumerate(SDK_JOINT_NAMES):
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid < 0:
                raise ValueError(f"Missing joint {jname} in MuJoCo model")
            self._qpos_idx[i] = self.model.jnt_qposadr[jid]
            self._qvel_idx[i] = self.model.jnt_dofadr[jid]

        self._goal_mocap_id = -1
        gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "goal_marker")
        if gid >= 0:
            self._goal_mocap_id = int(self.model.body_mocapid[gid])

        self._wheel_geom_to_idx: dict[int, int] = {}
        for idx, gname in enumerate((
            "FR_foot_collision_0",
            "FL_foot_collision_0",
            "RR_foot_collision_0",
            "RL_foot_collision_0",
        )):
            w_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, gname)
            if w_gid < 0:
                raise ValueError(f"Missing wheel collision geom {gname} in MuJoCo model")
            self._wheel_geom_to_idx[int(w_gid)] = idx

        self.wheel_geoms = np.array(list(self._wheel_geom_to_idx), dtype=int)
        self.mono_ns = int(1000 * MS)
        self.tick = 1
        self._prev_lin_vel_w = np.zeros(3, dtype=np.float64)
        self._cmd_fifo: deque[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = deque()
        self.reset(init_pose=init_pose)

    def reset(self, *, init_pose: str = "standing") -> None:
        self._mj.mj_resetData(self.model, self.data)
        if init_pose == "folded":
            q_init = FOLDED_Q_SDK.copy()
            # Lower initial root z so folded robot settles gently on floor
            self.data.qpos[2] -= 0.25
        elif init_pose == "standing":
            q_init = STAND_Q_SDK.copy()
            self.data.qpos[2] -= 0.02
        else:
            raise ValueError(f"Unknown init_pose: {init_pose}")

        self.data.qpos[self._qpos_idx] = q_init
        self.data.qvel[:] = 0.0
        self._mj.mj_forward(self.model, self.data)

        self._cmd_fifo.clear()
        if init_pose == "folded":
            # Settle in factory-like folded rest posture, then release to passive kd=3 damping before arm()
            kp_f = np.array([35.0, 45.0, 45.0] * 4 + [0.0] * 4)
            kd_f = np.array([4.0, 4.0, 4.0] * 4 + [3.0] * 4)
            fold_hold = (q_init.copy(), np.zeros(16), kp_f, kd_f, np.zeros(16))
            for _ in range(self.delay_ticks + 1):
                self._cmd_fifo.append(fold_hold)
            for _ in range(90):
                self.step_physics_5ms(*fold_hold)
            zero_cmd = (np.zeros(16), np.zeros(16), np.zeros(16), np.full(16, 3.0), np.zeros(16))
            for _ in range(60):
                self.step_physics_5ms(*zero_cmd)
        else:
            kp = np.array([60.0, 80.0, 80.0] * 4 + [0.0] * 4)
            kd = np.array([5.0, 4.0, 4.0] * 4 + [3.0] * 4)
            hold_cmd = (q_init.copy(), np.zeros(16), kp, kd, np.zeros(16))
            for _ in range(self.delay_ticks + 1):
                self._cmd_fifo.append(hold_cmd)
            for _ in range(100):
                self.step_physics_5ms(*hold_cmd)

        self.mono_ns = int(1000 * MS)
        self.tick = 1
        self._prev_lin_vel_w = self.data.qvel[:3].copy()

    def set_goal_marker(self, goal_w: np.ndarray) -> None:
        if self._goal_mocap_id >= 0:
            self.data.mocap_pos[self._goal_mocap_id] = [float(goal_w[0]), float(goal_w[1]), float(goal_w[2]) + 0.18]

    def wheels_touching_geoms(
        self,
        geom_names: tuple[str, ...],
        *,
        surface_z: float | None = None,
        z_tol: float = 0.08,
    ) -> set[int]:
        """Return subset of wheel indices `{0:FR, 1:FL, 2:RR, 3:RL}` bearing vertical load on top of `geom_names`."""
        target_ids = set()
        for name in geom_names:
            gid = self._mj.mj_name2id(self.model, self._mj.mjtObj.mjOBJ_GEOM, name)
            if gid >= 0:
                target_ids.add(int(gid))
        if not target_ids:
            return set()
        touched: set[int] = set()
        ncon = int(self.data.ncon)
        for i in range(ncon):
            c = self.data.contact[i]
            if float(c.dist) > 0.005:
                continue
            # Require upward-supporting contact normal (reject vertical sidewall bumps!)
            if abs(float(c.frame[2])) < 0.70:
                continue
            if surface_z is not None and abs(float(c.pos[2]) - float(surface_z)) > z_tol:
                continue
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 in self._wheel_geom_to_idx and g2 in target_ids:
                touched.add(self._wheel_geom_to_idx[g1])
            elif g2 in self._wheel_geom_to_idx and g1 in target_ids:
                touched.add(self._wheel_geom_to_idx[g2])
        return touched

    def root_pose_w(self) -> np.ndarray:
        """World pose [x, y, z, qw, qx, qy, qz] (float64)."""
        out = np.empty(7, dtype=np.float64)
        out[:3] = self.data.qpos[:3]
        out[3:] = self.data.qpos[3:7]
        out[3:] /= max(1e-12, np.linalg.norm(out[3:]))
        return out

    def read_feedback(self) -> np.ndarray:
        """Construct exact 1-element DTYPE (200 bytes) Feedback matching hardware/perception/frames.py."""
        rec = np.zeros(1, dtype=DTYPE)
        rec[0]["mono"] = self.mono_ns
        rec[0]["tick"] = self.tick
        rec[0]["mode"][:] = 1
        rec[0]["q"][:] = self.data.qpos[self._qpos_idx].astype(np.float32)
        rec[0]["dq"][:] = self.data.qvel[self._qvel_idx].astype(np.float32)
        quat = self.data.qpos[3:7].copy()
        quat /= max(1e-12, np.linalg.norm(quat))
        rec[0]["quat"][:] = quat.astype(np.float32)
        # In MuJoCo freejoint, qvel[3:6] is body-frame angular velocity!
        rec[0]["gyro"][:] = self.data.qvel[3:6].astype(np.float32)
        acc_w = (self.data.qvel[:3] - self._prev_lin_vel_w) / 0.005 + np.array([0.0, 0.0, 9.81])
        rec[0]["acc"][:] = _quat_rot_inv(quat, acc_w).astype(np.float32)
        return rec[0]

    def _compute_applied_torque(
        self,
        q_target: np.ndarray,
        dq_target: np.ndarray,
        kp: np.ndarray,
        kd: np.ndarray,
        tau_ff: np.ndarray,
    ) -> np.ndarray:
        q = self.data.qpos[self._qpos_idx]
        dq = self.data.qvel[self._qvel_idx]
        effort = kp * (q_target - q) + kd * (dq_target - dq) + tau_ff
        same_dir = (dq * effort) > 0.0
        peak = np.where(same_dir, Y1_SDK, Y2_SDK)
        scale = np.clip((X2_SDK - np.abs(dq)) / (X2_SDK - X1_SDK), 0.0, 1.0)
        max_effort = np.where(np.abs(dq) < X1_SDK, peak, peak * scale)
        clipped = np.clip(effort, -max_effort, max_effort)
        friction = FS_SDK * np.tanh(dq / VA_SDK) + FD_SDK * dq
        return clipped - friction

    def step_physics_5ms(
        self,
        q_cmd: np.ndarray,
        dq_cmd: np.ndarray,
        kp: np.ndarray,
        kd: np.ndarray,
        tau_ff: np.ndarray | None = None,
    ) -> None:
        t_ff = np.zeros(16, dtype=np.float64) if tau_ff is None else np.asarray(tau_ff, dtype=np.float64)
        packet = (
            np.asarray(q_cmd, dtype=np.float64).copy(),
            np.asarray(dq_cmd, dtype=np.float64).copy(),
            np.asarray(kp, dtype=np.float64).copy(),
            np.asarray(kd, dtype=np.float64).copy(),
            t_ff.copy(),
        )
        self._cmd_fifo.append(packet)
        while len(self._cmd_fifo) > self.delay_ticks + 1:
            self._cmd_fifo.popleft()
        active = self._cmd_fifo[0]
        self._prev_lin_vel_w = self.data.qvel[:3].copy()
        self.data.ctrl[:] = self._compute_applied_torque(*active)
        self._mj.mj_step(self.model, self.data)
        self.mono_ns += int(5 * MS)
        self.tick += 1

    def step_policy_20ms(self, phys_sdk_16: np.ndarray) -> None:
        """Apply 16-D SDK physical targets (12 leg q rad + 4 wheel dq rad/s) for 4 x 5 ms sub-ticks."""
        phys = np.asarray(phys_sdk_16, dtype=np.float64)
        q_cmd = np.zeros(16, dtype=np.float64)
        dq_cmd = np.zeros(16, dtype=np.float64)
        q_cmd[:12] = phys[:12]
        dq_cmd[12:] = phys[12:]
        kp = np.array([40.0] * 12 + [0.0] * 4, dtype=np.float64)
        kd = np.array([1.0] * 12 + [0.5] * 4, dtype=np.float64)
        for _ in range(4):
            self.step_physics_5ms(q_cmd, dq_cmd, kp, kd)
