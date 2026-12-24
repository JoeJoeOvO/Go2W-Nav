"""Deceleration and quiet-stand parking state machine for V3 (dual-skill) and V4 (4-skill gait3)."""
import numpy as np
from inference.observations import gravity
from inference.sequence import History, HistoryV4

CAP = 1.5
ENTRY = .5
DECEL = 20
BLEND = 20
STAND_SDK_12 = np.array([0.0, 0.8, -1.5] * 4, dtype=np.float32)


def smooth(t):
    t = min(1., max(0., t))
    return t * t * (3 - 2 * t)


def _near_phase_zero(phase: float) -> bool:
    return phase <= 0.08 or phase >= 0.92


def enter_gait(h):
    """Transition into Rolling for controlled wheel braking once any periodic cycle wraps near phase 0."""
    if isinstance(h, HistoryV4):
        if h.skill != 0:
            if h.remaining > 1e-6:
                return False
            if h.skill in (1, 2) and not _near_phase_zero(float(h.phase)):
                return False
            u = np.zeros(6, dtype='f')
            cur_vx = float(h.slew if h.skill == 3 else h.cmd[0])
            cur_vy = 0.0 if h.skill == 3 else float(h.cmd[1])
            u[0] = np.clip((cur_vx - (-1.0)) / (2.4 - (-1.0)) * 2.0 - 1.0, -1.0, 1.0)
            u[1] = np.clip((cur_vy - (-0.15)) / (0.15 - (-0.15)) * 2.0 - 1.0, -1.0, 1.0)
            u[2] = np.clip(float(h.cmd[2]) / 2.4, -1.0, 1.0)
            u[3] = np.clip((0.34 - 0.22) / (0.46 - 0.22) * 2.0 - 1.0, -1.0, 1.0)
            h.select(0, u)
            # Preserve pre-switch 2D command velocity so braking ramps smoothly with zero 1-tick step jump.
            h.cmd[0] = np.float32(cur_vx)
            h.cmd[1] = np.float32(cur_vy)
        return h.skill == 0
    if h.skill == 1:
        if h.remaining > 1e-6:
            return False
        cur_vx = float(h.slew)
        u = np.zeros(12, dtype='f')
        u[0] = np.clip(cur_vx / h.gait_vx_max, -1.0, 1.0)
        u[2] = np.clip(h.cmd[2] / np.pi, -1.0, 1.0)
        u[8] = 1.
        h.select(0, u)
        h.cmd[0] = np.float32(cur_vx)
        h.cmd[1] = np.float32(0.0)
    elif h.skill == 0 and float(h.cmd[8]) < 0.9:
        # V3 periodic Trot/Bound inside Gait (duty factor 0.5): wait for lock & phase wrap before switching to Rolling
        if h.remaining > 1e-6 or not _near_phase_zero(float(h.phase)):
            return False
        cur_vx = float(h.cmd[0])
        cur_vy = float(h.cmd[1])
        u = np.zeros(12, dtype='f')
        u[0] = np.clip(cur_vx / h.gait_vx_max, -1.0, 1.0)
        u[1] = np.clip(cur_vy / 1.0, -1.0, 1.0)
        u[2] = np.clip(float(h.cmd[2]) / np.pi, -1.0, 1.0)
        u[8] = 1.
        h.remaining = np.float32(0.0)
        h.select(0, u)
        h.cmd[0] = np.float32(cur_vx)
        h.cmd[1] = np.float32(cur_vy)
    if h.skill != 0 or float(h.cmd[8]) < 0.9:
        raise ValueError('unsupported skill')
    return True


def terminal_command(initial, n, ticks=DECEL, neutral=True):
    target = initial.copy()
    target[:3] = 0.
    if neutral:
        if len(target) == 6:
            target[[3, 4, 5]] = [.34, 0., 0.]
        else:
            target[[3, 10, 11]] = [.34, 0., 0.]
    u = smooth(n / ticks)
    return initial * (1 - u) + target * u


def stand_prediction(raw, n, ticks=DECEL):
    raw_arr = np.asarray(raw, dtype=np.float32)
    if n <= ticks:
        return raw_arr.copy()
    u = np.float32(smooth((n - ticks) / BLEND))
    if u <= np.float32(0.0):
        return raw_arr.copy()
    if u >= np.float32(1.0):
        return np.zeros_like(raw_arr)
    return (raw_arr * (np.float32(1.0) - u)).astype(np.float32)


class CappedHistory(History):
    cap = CAP

    def choose(self, result):
        super().choose(result)
        if self.skill == 0:
            self.cmd[0] = np.clip(self.cmd[0], -self.cap, self.cap)


class CappedHistoryV4(HistoryV4):
    cap = CAP

    def __init__(self, *, cap=CAP, rolling_hold=0.4, climb_vx_max=1.5):
        super().__init__(rolling_hold=rolling_hold, climb_vx_max=min(float(climb_vx_max), float(cap)))
        self.cap = float(cap)

    def choose(self, result):
        super().choose(result)
        self.cmd[0] = np.clip(self.cmd[0], -self.cap, self.cap)


class Parking:
    """Latch entry once on final goal arrival and wait for observed standstill before reporting a stop."""
    def __init__(self, *, radius=ENTRY, cap=CAP, check_elevation=True):
        self.radius = float(radius)
        self.ticks = DECEL
        self.cap = float(cap)
        self.check_elevation = bool(check_elevation)
        self.start = self.end = self.last = None
        self.pending_brake = False
        self.entered_goal = False
        self.status = 'tracking'
        self.since = None
        self.distance = self.speed = None
        self.high = True

    def close(self, k, why):
        if self.end is None:
            self.end = k
            self.status = why

    def prepare(self, k, h, s, rel=None, prev=None, row=None):
        if self.end is not None:
            return False
        new = k % 5 == 0
        if new != (rel is not None):
            raise ValueError('scan schedule')
        if new:
            self.distance = float(np.linalg.norm(rel[0, :2]))
            dt = (int(row['stamp']) - int(prev['stamp'])) * 1e-9
            if not .05 <= dt <= .25 or not np.isfinite(self.distance):
                raise ValueError('invalid parking scan')
            self.speed = float(np.linalg.norm(row['pose'][:2] - prev['pose'][:2]) / dt)
            if not np.isfinite(self.speed):
                raise ValueError('invalid observed speed')
            # Goal z is local support elevation; body stands ~0.22-0.46 m above support.
            self.high = True if not self.check_elevation else bool(0.10 < -rel[0, 2] < 0.85)
            if self.start is None and not self.pending_brake and self.distance <= self.radius:
                if self.last is not None and self.last != k - 1 or not self.high:
                    self.close(k, 'ineligible')
                    return False
                self.pending_brake = True
                self.entered_goal = True

        if self.pending_brake and self.start is None:
            if enter_gait(h):
                self.pending_brake = False
                self.start = k
                self.initial = h.cmd.copy()
                planar_cmd_v = float(np.hypot(float(self.initial[0]), float(self.initial[1])))
                entry_v = max(float(self.speed or 0.0), planar_cmd_v)
                # Cubic smooth(u)=3u^2-2u^3 has peak slope 1.5 at u=0.5; keep 2D peak decel <= 2.8 m/s^2.
                self.ticks = max(DECEL, int(np.ceil((1.5 * entry_v / 2.8) * 50.0)))
                self.status = 'decelerating'

        if self.start is not None:
            if (self.last is not None and self.last != k - 1) or h.skill != 0 or not self.high or -gravity(s['quat'])[2] < .64:
                self.close(k, 'interrupted')
                return False
            n = k - self.start
            h.cmd[:] = terminal_command(self.initial, n, self.ticks)
            max_stop_dist = max(0.75, self.radius + 0.55 * (self.ticks / 50.0) * max(1.0, self.cap))
            # Strictly satisfy C++ Planner::at_stand (|q-stand|<0.30, tilt2<0.008, |dq|<=0.40, gyro<0.15)
            # and guarantee at least one exact zero-action stand frame (n > ticks + BLEND) was sent first.
            leg_stand_err = float(np.max(np.abs(np.asarray(s['q'][:12], dtype=np.float32) - STAND_SDK_12)))
            quiet = (
                n > self.ticks + BLEND
                and self.distance <= max_stop_dist
                and -gravity(s['quat'])[2] >= .985
                and leg_stand_err < .28
                and self.speed < .22
                and float(np.max(np.abs(s['dq']))) <= .38
                and np.linalg.norm(s['gyro']) < .14
            )
            if not quiet:
                self.since = None
            elif new:
                if self.since is None:
                    self.since = int(row['stamp'])
                if int(row['stamp']) - self.since >= 400_000_000:
                    self.close(k, 'observed_quiet')
                    return False
            if n >= self.ticks + BLEND + 140:
                self.close(k, 'timeout')
                return False
            self.status = 'decelerating' if n < self.ticks else ('blending' if n < self.ticks + BLEND else 'holding')
        self.last = k
        return True

    def preview(self, k, raw):
        candidate = raw if self.start is None else stand_prediction(raw, k - self.start, self.ticks)
        return dict(stage=self.status, candidate=candidate.tolist(), observed_speed=self.speed)
