"""Deterministic V3 (dual-skill) and V4 (4-skill gait3) command decoding and execution state machines."""
import math
import numpy as np

try:
    from .observations import features, features_v4, vector
except ImportError:
    from observations import features, features_v4, vector

F = np.float32
THRESHOLD = F(math.tanh(.4307273 * math.exp(-1)))
LOW = np.array([-2, -1, -math.pi, .22, 1.5, 0, 0, 0, .5, 0], dtype='f')
HIGH = np.array([2, 1, math.pi, .46, 4, .5, .5, .5, 1, .1], dtype='f')
CENTERS = np.array([[.5, 0, 0], [0, 0, .5]], dtype='f')

ROLLING_LOW = np.array([-1.0, -0.15, -2.4, 0.22, -0.25, -0.25], dtype='f')
ROLLING_HIGH = np.array([2.4, 0.15, 2.4, 0.46, 0.25, 0.25], dtype='f')
TROT_LOW = np.array([-1.4, -0.55, -2.2, 0.28, 2.0, 0.06], dtype='f')
TROT_HIGH = np.array([2.4, 0.55, 2.2, 0.40, 3.4, 0.18], dtype='f')
BOUND_LOW = np.array([-1.0, -0.20, -1.4, 1.9, 0.35, 0.08], dtype='f')
BOUND_HIGH = np.array([2.4, 0.20, 1.4, 2.5, 0.42, 0.14], dtype='f')

SKILL_NAMES_V3 = ('gait', 'climb')
SKILL_NAMES_V4 = ('rolling', 'trot', 'bound', 'climb')
HEAD_KEYS_V4 = ('rolling_mean', 'trot_mean', 'bound_mean', 'climb_mean')


def decode(skill, u, *, gait_vx_max=2.0):
    u = vector(u, 12).clip(-1, 1)
    cmd = np.zeros(12, dtype='f')
    if skill == 1:
        cmd[0] = 1 + F(.5) * u[0]
        cmd[2] = F(math.pi) * u[2]
    elif skill == 0:
        cmd[:10] = LOW + (u[:10] + 1) * (HIGH - LOW) / 2
        if gait_vx_max != 2.0:
            limit = F(gait_vx_max)
            cmd[0] = -limit + (u[0] + F(1)) * (F(2) * limit) / F(2)
        cmd[10:] = u[10:] * F(math.pi / 9)
        if u[8] > THRESHOLD:
            cmd[4:10] = [2.5, 0, 0, 0, 1, 0]
        else:
            index = ((cmd[5:8] - CENTERS) ** 2).sum(1).argmin()
            noise = u[5:8] * F(5 / 360)
            a, b, c = noise
            spread = np.ptp([b + c, a + c, a, b])
            noise *= min(F(1), F(10 / 360) / max(spread, F(1e-8)))
            cmd[5:8] = CENTERS[index] + noise
            cmd[8] = .5
    else:
        raise ValueError('unsupported skill')
    return cmd


def _affine_v4(u6, low, high, yaw_limit):
    lo = low.copy()
    hi = high.copy()
    lo[2] = max(float(lo[2]), -yaw_limit)
    hi[2] = min(float(hi[2]), yaw_limit)
    return F(0.5) * (u6 + F(1.0)) * (hi - lo) + lo


def decode_v4(skill, u, *, max_yaw_rate=math.pi, climb_vx_max=1.5):
    u = vector(u, 6).clip(-1, 1)
    cmd = np.zeros(6, dtype='f')
    yaw_lim = float(max_yaw_rate)
    if skill == 0:
        cmd[:] = _affine_v4(u, ROLLING_LOW, ROLLING_HIGH, yaw_lim)
    elif skill == 1:
        cmd[:] = _affine_v4(u, TROT_LOW, TROT_HIGH, yaw_lim)
    elif skill == 2:
        cmd[:] = _affine_v4(u, BOUND_LOW, BOUND_HIGH, min(1.4, yaw_lim))
    elif skill == 3:
        lo_vx = F(0.5)
        hi_vx = F(climb_vx_max)
        cmd[0] = lo_vx + F(0.5) * (u[0] + F(1.0)) * (hi_vx - lo_vx)
        cmd[1] = F(0.0)
        cmd[2] = F(yaw_lim) * u[2]
    else:
        raise ValueError(f'unsupported V4 skill: {skill}')
    return cmd


class History:
    """V3 Dual-skill batch-one state machine (20 ms, 0.4 s rolling hold, climb vx max 1.5)."""
    abi = "go2w-gait-climb-v3/10hz/67+3/12-3"
    skill_names = SKILL_NAMES_V3

    def __init__(self, *, gait_vx_max=2.0):
        if gait_vx_max not in (1.5, 2.0):
            raise ValueError("unsupported Gait forward range")
        self.gait_vx_max = float(gait_vx_max)
        self.skill = 0
        self.cmd = np.zeros(12, dtype='f')
        self.cmd[[3, 4, 8]] = [.34, 2.5, 1]
        self.previous = np.zeros(16, dtype='f')
        self.phase = self.remaining = self.slew = F(0)

    def allowed(self):
        if self.remaining > 1e-6:
            return np.array([True, False], dtype=bool)
        return np.array([True, True], dtype=bool)

    def observe(self, measured, *, part='both'):
        return features(measured, self.previous, self.skill, self.cmd, self.phase, self.remaining, self.slew,
                        part=part)

    def choose(self, result):
        skill = 0 if self.remaining > 1e-6 else int(result['logits'].argmax())
        head = result['climb_mean' if skill else 'gait_mean'][0]
        u = np.zeros(12, dtype='f')
        u[:len(head)] = np.tanh(head)
        self.select(skill, u)

    def select(self, skill, u):
        command = decode(skill, u, gait_vx_max=self.gait_vx_max)
        if skill == 1:
            if self.remaining > 1e-6:
                raise ValueError('Gait hold active')
            if self.skill != 1:
                self.slew = F(np.clip(self.cmd[0], -1, 1.5))
        else:
            if self.remaining > 1e-6:
                command[4:10] = self.cmd[4:10]
            else:
                self.remaining = F(1)
            if self.skill != 0:
                self.phase = F(0)
        self.cmd, self.skill = command, skill

    def actor(self, measured):
        self.slew += F(np.clip(self.cmd[0] - self.slew, -.04, .04))
        return self.observe(measured, part='actor')[1]

    def advance(self, action):
        self.previous = vector(action, 16).copy()
        if self.skill == 0:
            inc = F(.02) * self.cmd[4]
            self.phase = (self.phase + inc) % F(1)
            self.remaining = max(self.remaining - inc, F(0))


class HistoryV4:
    """V4 4-skill gait3 batch-one state machine matching PyTorch FrozenSkills(skill_set='gait3')."""
    abi = "go2w-gait3-climb-v4/10hz/65+3/6-6-6-3"
    skill_names = SKILL_NAMES_V4

    def __init__(self, *, rolling_hold=0.4, climb_vx_max=1.5):
        self.rolling_hold = float(rolling_hold)
        self.climb_vx_max = float(climb_vx_max)
        self.skill = 0
        self.cmd = np.zeros(6, dtype='f')
        self.cmd[3] = F(0.34)
        self.previous = np.zeros(16, dtype='f')
        self.phase = self.remaining = self.slew = F(0)

    def allowed(self):
        if self.remaining > 1e-6:
            mask = np.zeros(4, dtype=bool)
            mask[self.skill] = True
            return mask
        return np.ones(4, dtype=bool)

    def observe(self, measured, *, part='both'):
        return features_v4(measured, self.previous, self.skill, self.cmd, self.phase, self.remaining, self.slew,
                           part=part)

    def choose(self, result):
        legal = self.allowed()
        logits = np.asarray(result['logits'][0], dtype=np.float32).copy()
        logits[~legal] = -np.inf
        skill = int(logits.argmax())
        head = result[HEAD_KEYS_V4[skill]][0]
        u = np.zeros(6, dtype='f')
        u[:len(head)] = np.tanh(head)
        self.select(skill, u)

    def select(self, skill, u):
        legal = self.allowed()
        if skill not in (0, 1, 2, 3) or not legal[skill]:
            raise ValueError(f'Skill {skill} is not currently executable (allowed={legal.tolist()})')
        prev_skill = self.skill
        prev_vx = float(self.cmd[0])
        switched = prev_skill != skill
        decoded = decode_v4(skill, u, climb_vx_max=self.climb_vx_max)
        holding = (self.remaining > 1e-6) and (not switched)
        if skill in (1, 2):
            if holding:
                decoded[3:6] = self.cmd[3:6]
            else:
                self.remaining = F(1.0 if self.rolling_hold > 0 else 0.0)
            if switched:
                self.phase = F(0.0)
        else:
            if not holding:
                self.remaining = F(self.rolling_hold if self.rolling_hold > 0 else 0.0)
        self.cmd = decoded
        self.skill = skill
        if switched and skill == 3:
            seed_vx = prev_vx if prev_skill != 3 else 0.0
            self.slew = F(np.clip(seed_vx, -1.0, self.climb_vx_max))

    def actor(self, measured):
        self.slew += F(np.clip(self.cmd[0] - self.slew, -.04, .04))
        return self.observe(measured, part='actor')[1]

    def advance(self, action):
        self.previous = vector(action, 16).copy()
        if self.skill in (1, 2):
            freq = self.cmd[4] if self.skill == 1 else self.cmd[3]
            inc = F(.02) * F(freq)
            self.phase = (self.phase + inc) % F(1)
            self.remaining = max(self.remaining - inc, F(0))
        else:
            self.remaining = max(self.remaining - F(.02), F(0))


def make_history(abi):
    if abi == HistoryV4.abi or abi == "v4":
        return HistoryV4()
    if abi == History.abi or abi == "v3":
        return History()
    raise ValueError(f"Unsupported deployment ABI: {abi}")
