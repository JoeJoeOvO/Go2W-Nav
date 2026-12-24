"""Supervised multi-skill (V3 dual-skill or V4 4-skill gait3) deployment controller."""
import numpy as np

from inference.observations import DEFAULT, SDK, feedback, geometry, vector
from inference.runtime import ABI, ABI_V4
from control.lowlevel.condition import condition_pair, physical
from control.parking import CAP, ENTRY, CappedHistory, CappedHistoryV4, Parking, stand_prediction
from perception.frames import ROW, estimate, validate


# Diagnostic tags in MotionRecord. The skill index itself differs between V3 and V4.
_SKILL_TAGS = {"gait": 1, "climb": 2, "rolling": 3, "trot": 4, "bound": 5}


def skill_tag(policy):
    return _SKILL_TAGS.get(policy.h.skill_names[policy.h.skill], 255)


class Inhibit(RuntimeError):
    pass


def require(ok, why):
    if not ok:
        raise Inhibit(why)


def planner_grid(grid):
    # Write the two binary masks directly to the contiguous FP32 network input.
    if grid.shape != (18, 32, 48) or grid.dtype != np.uint8:
        raise ValueError('unexpected packed OCC')
    occ = np.empty((1, 2, 18, 32, 48), dtype=np.float32)
    np.greater_equal(grid, 2, out=occ[0, 0])
    np.greater_equal(grid, 1, out=occ[0, 1])
    return occ


def _infer_abi(nets):
    if '__abi__' in nets:
        return nets['__abi__']
    if all(k in nets for k in ('rolling', 'trot', 'bound', 'climb')):
        return ABI_V4
    return ABI


def step(history, nets, model, state, decision=None, *, defer_advance=False):
    m = feedback(state['q'], state['dq'], state['gyro'], state['quat'])
    if decision is not None:
        grid, rel, delta = decision
        result = nets[model].infer(dict(
            occ=planner_grid(grid),
            proprio=history.observe(m, part='planner')[0],
            goal=rel,
            scan_delta=delta,
        ))
        history.choose(result)
    actor = history.actor(m)
    skill_key = history.skill_names[history.skill]
    raw = nets[skill_key].infer(dict(obs=actor))['action'][0]
    if not defer_advance:
        history.advance(raw)
    return raw


class Policy:
    """Closed-loop 10 Hz Planner + 50 Hz Skill supervisor supporting single or multi-waypoint 3D routes."""
    def __init__(
        self,
        nets,
        goal,
        *,
        planner_name=None,
        cap=CAP,
        goal_radius=ENTRY,
        waypoint_radius=0.55,
        startup_ramp_steps=50,
        check_elevation=True,
        strict_envelope=True,
        waypoint_gate_fn=None,
    ):
        self.nets = nets
        self.planner_name = planner_name or nets.get('__planner__', 'mixed')
        require(self.planner_name == nets.get('__planner__', self.planner_name), 'wrong planner binding')
        self.final_goal_only = nets.get('__navigation_version__', 2) == 3
        self.abi = _infer_abi(nets)
        arr = np.asarray(goal, dtype=np.float32)
        if arr.ndim == 1:
            self.waypoints = [vector(arr, 3).copy()]
        elif arr.ndim == 2 and arr.shape[1] == 3 and len(arr) >= 1:
            self.waypoints = [vector(w, 3).copy() for w in arr]
        else:
            raise ValueError('goal must have shape (3,) or (K, 3)')
        self.waypoint_index = 0
        self.waypoint_radius = float(waypoint_radius)
        self.waypoint_gate_fn = waypoint_gate_fn
        self.goal = self.waypoints[0]
        self.cap = float(cap)
        self.startup_ramp_steps = int(startup_ramp_steps)
        self.check_elevation = bool(check_elevation)
        self.strict_envelope = bool(strict_envelope)
        if self.abi == ABI_V4:
            self.h = CappedHistoryV4(cap=self.cap, climb_vx_max=min(1.5, self.cap))
        else:
            self.h = CappedHistory(gait_vx_max=nets.get('__gait_vx_max__', 2.0))
            self.h.cap = self.cap
        self.park = Parking(radius=goal_radius, cap=self.cap, check_elevation=check_elevation)
        self.k = self.stamp = 0
        self._last_waypoint_advance_stamp = 0
        self.previous = None
        self._last_pair = None

    def predict(self, s, now, rows):
        k = self.k
        inp = rel = a = b = None
        if k % 5 == 0:
            require(rows is not None and rows.dtype == ROW and rows.shape == (2,), 'OCC layout')
            a_in, b_in = rows
            # Tolerate asynchronous 10 Hz scan cadence where two consecutive 100 ms ticks observe
            # the same latest delivered scan (<185 ms old), compensated via scan_delta.
            if self.stamp != 0 and int(b_in['stamp']) == self.stamp and self._last_pair is not None:
                a, b = self._last_pair
            else:
                validate(rows)
                require(self.stamp == 0 or int(b_in['stamp']) > self.stamp, 'scan time reversal')
                a, b = a_in.copy(), b_in.copy()
                self._last_pair = (a, b)
                self.stamp = int(b['stamp'])
            pose = estimate(a, b, now)
            # Advance at most ONE intermediate 3D waypoint per distinct physical scan `stamp`,
            # verifying XY radius, support elevation, and optional support-surface contact gate.
            if self.waypoint_index + 1 < len(self.waypoints) and self.stamp != self._last_waypoint_advance_stamp:
                rel_wp, _ = geometry(self.waypoints[self.waypoint_index], pose, b['pose'])
                xy_ok = float(np.linalg.norm(rel_wp[0, :2])) <= self.waypoint_radius
                z_ok = True if not self.check_elevation else bool(0.10 < -rel_wp[0, 2] < 0.85)
                if self.waypoint_gate_fn is None:
                    advance_ok = xy_ok and z_ok
                else:
                    advance_ok = bool(self.waypoint_gate_fn(self.waypoint_index, xy_ok)) and z_ok
                if advance_ok:
                    self.waypoint_index += 1
                    self.goal = self.waypoints[self.waypoint_index]
                    self._last_waypoint_advance_stamp = self.stamp
            # Navigation v3 keeps physical passage checks but hides intermediate targets.
            rel, delta = geometry(self.waypoints[-1] if self.final_goal_only else self.goal, pose, b['pose'])
            inp = b['data'], rel, delta

        is_final_goal = (self.waypoint_index + 1 == len(self.waypoints))
        if is_final_goal:
            if not self.park.prepare(k, self.h, s, rel, a, b):
                require(self.park.status == 'observed_quiet', self.park.status)
                return None

        active_decision = inp if (self.park.start is None and not self.park.pending_brake) else None
        raw = step(self.h, self.nets, self.planner_name, s, active_decision, defer_advance=True)
        require(
            np.isfinite(raw).all()
            and np.isfinite(self.h.cmd).all()
            and abs(self.h.cmd[0]) <= self.cap + 1e-4,
            'policy output',
        )
        raw_f32 = np.asarray(raw, dtype=np.float32)
        if is_final_goal and self.park.start is not None:
            candidate = stand_prediction(raw_f32, k - self.park.start, self.park.ticks)
        else:
            candidate = raw_f32
        if self.startup_ramp_steps > 0 and k < self.startup_ramp_steps:
            scale = np.float32(min(1.0, float(k + 1) / float(self.startup_ramp_steps)))
            if scale < np.float32(1.0):
                candidate = (candidate * scale).astype(np.float32)
        intervened = not np.array_equal(candidate, raw_f32)
        proposal_draft, checked_draft = condition_pair(
            candidate,
            s,
            now,
            previous=self.previous,
            strict_envelope=self.strict_envelope,
        )
        self.previous = checked_draft
        phys = physical(checked_draft)
        # ABI previous-action contract: bit-exact actor `raw` whenever unmodified; post-supervision
        # effective normalized action whenever startup ramp, parking blend, or target projection intervened.
        if not intervened and checked_draft is proposal_draft:
            applied_raw = raw
        else:
            applied_policy = phys[SDK]
            applied_raw = np.r_[
                (applied_policy[:12] - DEFAULT) / np.float32(0.25),
                applied_policy[12:] / np.float32(10.0),
            ].astype(np.float32)
        self.h.advance(applied_raw)
        self.k += 1
        return phys
