"""Compile and bind the production C++ `Guard/Planner/Cycle` headers for closed-loop Sim2Sim."""
from __future__ import annotations

import ctypes as ct
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import stat
import subprocess
import tempfile
import numpy as np

from perception.frames import DTYPE

HERE = Path(__file__).resolve().parent
HARDWARE = HERE.parent
_SOURCES = (
    HERE / "native_slot_shim.cpp",
    HARDWARE / "control/stand/gate.hpp",
    HARDWARE / "control/stand/planner.hpp",
    HARDWARE / "control/stand/cycle.hpp",
    HARDWARE / "control/damping/gate.hpp",
    HARDWARE / "control/handoff/session.hpp",
)
_CACHED_LIB: tuple[str, ct.CDLL] | None = None


_LOWCMD_STUB = r"""#pragma once
#include <array>
#include <cstdint>
#include <cstring>
namespace unitree_go { namespace msg { namespace dds_ {
struct MotorCmd_ {
    uint8_t mode_{}; uint8_t pad_[3]{};
    float q_{}, dq_{}, tau_{}, kp_{}, kd_{};
    std::array<uint32_t, 3> reserve_{};
    uint8_t& mode() { return mode_; } uint8_t mode() const { return mode_; }
    float& q() { return q_; } float q() const { return q_; }
    float& dq() { return dq_; } float dq() const { return dq_; }
    float& tau() { return tau_; } float tau() const { return tau_; }
    float& kp() { return kp_; } float kp() const { return kp_; }
    float& kd() { return kd_; } float kd() const { return kd_; }
};
struct LowCmd_ {
    std::array<uint8_t, 2> head_{}; uint8_t level_flag_{}; uint8_t frame_reserve_{};
    std::array<uint32_t, 2> sn_{}; std::array<uint32_t, 2> version_{};
    uint16_t bandwidth_{}; uint16_t pad0_{};
    std::array<MotorCmd_, 20> motor_cmd_{};
    uint32_t bms_cmd_{}; std::array<uint8_t, 40> wireless_remote_{};
    std::array<uint8_t, 12> led_{}; std::array<uint8_t, 2> fan_{};
    uint8_t gpio_{}; uint8_t pad1_{}; uint32_t reserve_{}; uint32_t crc_{};
    std::array<uint8_t, 2>& head() { return head_; } const std::array<uint8_t, 2>& head() const { return head_; }
    uint8_t& level_flag() { return level_flag_; } uint8_t level_flag() const { return level_flag_; }
    std::array<MotorCmd_, 20>& motor_cmd() { return motor_cmd_; } const std::array<MotorCmd_, 20>& motor_cmd() const { return motor_cmd_; }
    uint32_t& crc() { return crc_; } uint32_t crc() const { return crc_; }
    bool operator==(const LowCmd_& o) const { return std::memcmp(this, &o, sizeof(LowCmd_)) == 0; }
};
static_assert(sizeof(MotorCmd_) == 36 && sizeof(LowCmd_) == 812);
}}}
"""

_LOWSTATE_STUB = r"""#pragma once
#include <array>
#include <cstdint>
namespace unitree_go { namespace msg { namespace dds_ {
struct MotorState_ {
    uint8_t mode_{}; int16_t temperature_{}; float q_{}, dq_{}, tau_est_{};
    uint8_t& mode() { return mode_; } uint8_t mode() const { return mode_; }
    int16_t& temperature() { return temperature_; } int16_t temperature() const { return temperature_; }
    float& q() { return q_; } float q() const { return q_; }
    float& dq() { return dq_; } float dq() const { return dq_; }
    float& tau_est() { return tau_est_; } float tau_est() const { return tau_est_; }
};
struct IMUState_ {
    std::array<float, 4> quaternion_{{1.f, 0.f, 0.f, 0.f}};
    std::array<float, 3> gyroscope_{}; std::array<float, 3> accelerometer_{};
    std::array<float, 4>& quaternion() { return quaternion_; } const std::array<float, 4>& quaternion() const { return quaternion_; }
    std::array<float, 3>& gyroscope() { return gyroscope_; } const std::array<float, 3>& gyroscope() const { return gyroscope_; }
    std::array<float, 3>& accelerometer() { return accelerometer_; } const std::array<float, 3>& accelerometer() const { return accelerometer_; }
};
struct BmsState_ { uint8_t soc_{}; uint8_t& soc() { return soc_; } uint8_t soc() const { return soc_; } };
struct LowState_ {
    uint32_t tick_{}; std::array<MotorState_, 20> motor_state_{};
    IMUState_ imu_state_{}; BmsState_ bms_state_{}; std::array<uint8_t, 40> wireless_remote_{};
    uint32_t& tick() { return tick_; } uint32_t tick() const { return tick_; }
    std::array<MotorState_, 20>& motor_state() { return motor_state_; } const std::array<MotorState_, 20>& motor_state() const { return motor_state_; }
    IMUState_& imu_state() { return imu_state_; } const IMUState_& imu_state() const { return imu_state_; }
    BmsState_& bms_state() { return bms_state_; } const BmsState_& bms_state() const { return bms_state_; }
    std::array<uint8_t, 40>& wireless_remote() { return wireless_remote_; } const std::array<uint8_t, 40>& wireless_remote() const { return wireless_remote_; }
};
}}}
"""


def _ensure_private_dir(path: Path) -> None:
    path.mkdir(mode=0o700, exist_ok=True)
    st = os.lstat(path)
    if not stat.S_ISDIR(st.st_mode):
        raise RuntimeError(f"native sim cache directory is not a real directory: {path}")
    if st.st_uid != os.geteuid():
        raise RuntimeError(f"native sim cache directory UID mismatch: {path}")
    if (st.st_mode & 0o077) != 0:
        os.chmod(path, 0o700)
        st = os.lstat(path)
        if (st.st_mode & 0o077) != 0:
            raise RuntimeError(f"native sim cache directory has insecure permissions: {path}")


def _verify_private_file(path: Path) -> bool:
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return False
    if not stat.S_ISREG(st.st_mode):
        raise RuntimeError(f"native sim artifact is not a regular file: {path}")
    if st.st_uid != os.geteuid() or (st.st_mode & 0o022) != 0 or st.st_size <= 0:
        raise RuntimeError(f"native sim artifact failed ownership/mode check: {path}")
    return True


def load_native_sim_lib() -> ct.CDLL:
    """Compile (once per content SHA-256, race-safe per UID) and load `libgo2w_sim_slot.so`."""
    global _CACHED_LIB
    h = hashlib.sha256()
    for src in _SOURCES:
        h.update(src.read_bytes())
    h.update(_LOWCMD_STUB.encode())
    h.update(_LOWSTATE_STUB.encode())
    digest = h.hexdigest()[:16]
    if _CACHED_LIB is not None and _CACHED_LIB[0] == digest:
        return _CACHED_LIB[1]

    user_root = Path(tempfile.gettempdir()) / f"go2w_native_sim_u{os.geteuid()}"
    _ensure_private_dir(user_root)
    cache_dir = user_root / f"slot_{digest}"
    _ensure_private_dir(cache_dir)
    so_path = cache_dir / f"libgo2w_sim_slot_{digest}.so"
    lock_path = cache_dir / ".build.lock"
    open_flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    lock_fd = os.open(str(lock_path), open_flags, 0o600)
    try:
        lock_st = os.fstat(lock_fd)
        if not stat.S_ISREG(lock_st.st_mode) or lock_st.st_uid != os.geteuid():
            raise RuntimeError("invalid native sim build lockfile")
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        if not _verify_private_file(so_path):
            gxx = shutil.which("g++")
            if gxx is None:
                raise RuntimeError("g++ compiler required for native C++ Sim2Sim state-machine bridge")
            tag = f"{os.getpid()}_{os.urandom(4).hex()}"
            inc_root = cache_dir / f".inc_{tag}"
            tmp_so = cache_dir / f".tmp_{tag}.so"
            try:
                idl_dir = inc_root / "unitree" / "idl" / "go2"
                idl_dir.mkdir(parents=True, mode=0o700)
                (idl_dir / "LowCmd_.hpp").write_text(_LOWCMD_STUB)
                (idl_dir / "LowState_.hpp").write_text(_LOWSTATE_STUB)
                subprocess.run(
                    [
                        gxx,
                        "-std=c++17",
                        "-O2",
                        "-shared",
                        "-fPIC",
                        "-Wall",
                        "-Wextra",
                        "-Werror",
                        f"-I{inc_root}",
                        f"-I{HARDWARE / 'control/stand'}",
                        str(HERE / "native_slot_shim.cpp"),
                        "-o",
                        str(tmp_so),
                    ],
                    check=True,
                )
                os.chmod(tmp_so, 0o500)
                os.replace(tmp_so, so_path)
            finally:
                shutil.rmtree(inc_root, ignore_errors=True)
                if tmp_so.exists():
                    try:
                        tmp_so.unlink()
                    except OSError:
                        pass
        if not _verify_private_file(so_path):
            raise RuntimeError("compiled native sim library failed verification")
    finally:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        finally:
            os.close(lock_fd)

    lib = ct.CDLL(str(so_path))
    lib.sim_create.argtypes = [ct.c_int]
    lib.sim_create.restype = ct.c_void_p
    lib.sim_destroy.argtypes = [ct.c_void_p]
    lib.sim_destroy.restype = None
    lib.sim_arm.argtypes = [
        ct.c_void_p, ct.c_int64, ct.c_uint32,
        ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p,
    ]
    lib.sim_arm.restype = ct.c_int
    lib.sim_sample.argtypes = [
        ct.c_void_p, ct.c_int64, ct.c_uint32,
        ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p,
        ct.c_uint16, ct.c_uint8, ct.c_int16,
    ]
    lib.sim_sample.restype = ct.c_int
    lib.sim_slot_poll.argtypes = [
        ct.c_void_p, ct.c_int64, ct.c_int64, ct.c_int64,
        ct.c_void_p, ct.POINTER(ct.c_int64),
    ]
    lib.sim_slot_poll.restype = ct.c_int
    lib.sim_motion_detail.argtypes = [ct.c_void_p, ct.c_char_p, ct.c_int]
    lib.sim_motion_detail.restype = ct.c_int
    lib.sim_slot_reply.argtypes = [ct.c_void_p, ct.c_int64, ct.c_uint, ct.c_void_p, ct.c_int, ct.c_uint]
    lib.sim_slot_reply.restype = ct.c_int
    lib.sim_trip.argtypes = [ct.c_void_p, ct.c_int64, ct.c_char_p]
    lib.sim_trip.restype = None
    lib.sim_begin_settling.argtypes = [ct.c_void_p, ct.c_int64]
    lib.sim_begin_settling.restype = ct.c_int
    lib.sim_write_step.argtypes = [
        ct.c_void_p, ct.c_int64, ct.c_int, ct.c_int,
        ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.POINTER(ct.c_int),
    ]
    lib.sim_write_step.restype = ct.c_int
    lib.sim_get_state.argtypes = [
        ct.c_void_p, ct.POINTER(ct.c_int), ct.POINTER(ct.c_int64),
        ct.c_char_p, ct.c_int, ct.c_char_p, ct.c_int,
    ]
    lib.sim_get_state.restype = None
    _CACHED_LIB = (digest, lib)
    return lib


class NativeSimSession:
    """RAII wrapper around compiled C++ `Guard/Planner/Cycle` session."""

    F1_KEY = 64
    STOP_KEY = 0x220

    def __init__(self, *, parkour_mode: bool = False):
        self.lib = load_native_sim_lib()
        self.handle = self.lib.sim_create(1 if parkour_mode else 0)
        if not self.handle:
            raise RuntimeError("sim_create failed")
        self._fb_buf = np.zeros(1, dtype=DTYPE)
        self._meta = (ct.c_int64 * 5)()
        self._q = np.zeros(16, dtype=np.float32)
        self._dq = np.zeros(16, dtype=np.float32)
        self._kp = np.zeros(16, dtype=np.float32)
        self._kd = np.full(16, 3.0, dtype=np.float32)
        self._wrote = ct.c_int(0)
        self._ints = (ct.c_int * 10)()
        self._times = (ct.c_int64 * 2)()
        self._reason_buf = ct.create_string_buffer(64)
        self._settle_buf = ct.create_string_buffer(64)

    def close(self) -> None:
        if getattr(self, "handle", None):
            self.lib.sim_destroy(self.handle)
            self.handle = None

    def __enter__(self) -> NativeSimSession:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def arm(self, now_ns: int, fb: np.ndarray) -> None:
        q = np.ascontiguousarray(fb["q"], dtype=np.float32)
        dq = np.ascontiguousarray(fb["dq"], dtype=np.float32)
        quat = np.ascontiguousarray(fb["quat"], dtype=np.float32)
        gyro = np.ascontiguousarray(fb["gyro"], dtype=np.float32)
        acc = np.ascontiguousarray(fb["acc"], dtype=np.float32)
        rc = self.lib.sim_arm(
            self.handle, int(now_ns), int(fb["tick"]),
            q.ctypes.data, dq.ctypes.data, quat.ctypes.data, gyro.ctypes.data, acc.ctypes.data,
        )
        if rc != 0:
            st = self.state()
            raise RuntimeError(f"native C++ arm handshake failed (rc={rc}, reason={st['reason']})")

    def sample(
        self,
        now_ns: int,
        fb: np.ndarray,
        *,
        key_bits: int = 0,
        motor_mode: int = 1,
        motor_temp: int = 30,
    ) -> bool:
        q = np.ascontiguousarray(fb["q"], dtype=np.float32)
        dq = np.ascontiguousarray(fb["dq"], dtype=np.float32)
        quat = np.ascontiguousarray(fb["quat"], dtype=np.float32)
        gyro = np.ascontiguousarray(fb["gyro"], dtype=np.float32)
        acc = np.ascontiguousarray(fb["acc"], dtype=np.float32)
        return self.lib.sim_sample(
            self.handle, int(now_ns), int(fb["tick"]),
            q.ctypes.data, dq.ctypes.data, quat.ctypes.data, gyro.ctypes.data, acc.ctypes.data,
            int(key_bits), int(motor_mode), int(motor_temp),
        ) == 0

    def slot_poll(self, now_ns: int, arrival_ns: int, done_ns: int) -> tuple[int, np.ndarray, tuple[int, int, int, int, int]]:
        token = self.lib.sim_slot_poll(
            self.handle, int(now_ns), int(arrival_ns), int(done_ns),
            self._fb_buf.ctypes.data, self._meta,
        )
        meta = (
            int(self._meta[0]),
            int(self._meta[1]),
            int(self._meta[2]),
            int(self._meta[3]),
            int(self._meta[4]),
        )
        return int(token), self._fb_buf[0].copy(), meta

    def motion_detail(self) -> str | None:
        buf = ct.create_string_buffer(4096)
        size = self.lib.sim_motion_detail(self.handle, buf, len(buf))
        if not 0 <= size < len(buf):
            raise RuntimeError("invalid native motion detail length")
        return buf.value.decode("ascii") if size else None

    def slot_reply(self, now_ns: int, token: int, phys_target: np.ndarray | None, parked: bool, skill: int = 0) -> bool:
        if parked:
            ptr = None
        else:
            arr = np.ascontiguousarray(phys_target, dtype=np.float32)
            ptr = arr.ctypes.data
        return self.lib.sim_slot_reply(self.handle, int(now_ns), int(token), ptr, 1 if parked else 0, skill) == 0

    def trip(self, now_ns: int, reason: str) -> None:
        self.lib.sim_trip(self.handle, int(now_ns), reason.encode("ascii"))

    def begin_settling(self, now_ns: int) -> bool:
        return self.lib.sim_begin_settling(self.handle, int(now_ns)) == 1

    def write_step(
        self,
        now_ns: int,
        *,
        sole_ok: bool = True,
        deliver_echo: bool = True,
    ) -> tuple[bool, bool, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        alive = self.lib.sim_write_step(
            self.handle, int(now_ns), 1 if sole_ok else 0, 1 if deliver_echo else 0,
            self._q.ctypes.data, self._dq.ctypes.data, self._kp.ctypes.data, self._kd.ctypes.data,
            ct.byref(self._wrote),
        ) == 1
        return alive, bool(self._wrote.value), (
            self._q.astype(np.float64),
            self._dq.astype(np.float64),
            self._kp.astype(np.float64),
            self._kd.astype(np.float64),
        )

    def state(self) -> dict:
        self.lib.sim_get_state(
            self.handle, self._ints, self._times,
            self._reason_buf, 64, self._settle_buf, 64,
        )
        return {
            "phase": int(self._ints[0]),
            "stage": int(self._ints[1]),
            "cycle_phase": int(self._ints[2]),
            "settling": bool(self._ints[3]),
            "settle_done": bool(self._ints[4]),
            "writes": int(self._ints[5]),
            "matched": int(self._ints[6]),
            "settle_writes": int(self._ints[7]),
            "settle_attempted": bool(self._ints[8]),
            "hard_fault": bool(self._ints[9]),
            "settle_start_ns": int(self._times[0]),
            "settle_last_write_ns": int(self._times[1]),
            "reason": self._reason_buf.value.decode("ascii", errors="replace"),
            "settle_reason": self._settle_buf.value.decode("ascii", errors="replace"),
        }
