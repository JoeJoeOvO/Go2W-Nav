"""NumPy-only batch-one observation adapter for V3 (dual-skill) and V4 (4-skill gait3) deployment.

No ROS, network, action outputs or clocks. Feedback must already be time aligned.
Body axes are FLU and quaternion order is wxyz.
"""
import numpy as np

SDK = np.array([3,0,9,6, 4,1,10,7, 5,2,11,8, 13,12,15,14])
DEFAULT = np.array([0.]*4+[.8]*4+[-1.5]*4, dtype=np.float32)
FLAGS = np.eye(3, dtype=np.float32)
FLAGS4 = np.eye(4, dtype=np.float32)

ROLLING_SCALES = np.array([2.0, 2.0, 0.25, 2.0, 1.0, 1.0], dtype=np.float32)
TROT_SCALES = np.array([2.0, 2.0, 0.25, 2.0, 0.5, 5.0], dtype=np.float32)
BOUND_SCALES = np.array([2.0, 2.0, 0.25, 0.5, 2.0, 5.0], dtype=np.float32)
ACTOR_DIMS_V4 = (56, 58, 58, 53)


def vector(x, n):
    a = np.asarray(x, dtype=np.float32)
    if a.shape != (n,) or not np.isfinite(a).all():
        raise ValueError('invalid finite vector of length %d' % n)
    return a


def quaternion(q):
    q = vector(q, 4)
    norm = np.linalg.norm(q)
    if abs(norm-1) > 1e-3:
        raise ValueError('non-unit wxyz')
    return q/norm


def gravity(q):
    w,x,y,z = quaternion(q)
    return np.array([2*(w*y-x*z), -2*(w*x+y*z), -(w*w-x*x-y*y+z*z)], dtype=np.float32)


def yaw(q):
    w,x,y,z = quaternion(q)
    return np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))


def inverse_yaw(v, angle):
    x,y,z = v
    c,s = np.cos(angle),np.sin(angle)
    return np.array([c*x+s*y,c*y-s*x,z],dtype=np.float32)


def geometry(goal_w, current_pose, scan_pose):
    """All poses in the same world frame, xyz followed by wxyz."""
    now,old = vector(current_pose,7),vector(scan_pose,7)
    a,b = yaw(now[3:]),yaw(old[3:])
    goal = inverse_yaw(vector(goal_w,3)-now[:3],a)
    move = inverse_yaw(now[:3]-old[:3],b)
    turn = np.arctan2(np.sin(a-b), np.cos(a-b))
    delta = vector([*move,turn],4).clip(-2,2)
    return vector(goal,3)[None],delta[None]


def feedback(q_sdk, dq_sdk, gyro_b, orientation_wxyz):
    """First 16 SDK slots only, after the caller verifies the stream and frame."""
    joint = vector(q_sdk,16)[SDK]
    velocity = vector(dq_sdk,16)[SDK]
    return vector(gyro_b,3),gravity(orientation_wxyz),joint[:12]-DEFAULT,velocity


def features(measurements, previous, skill, command, phase, remaining, vx_slew, *, part='both'):
    """V3 dual-skill executor snapshot (67-D proprio, 66/53-D skill actor)."""
    if skill not in (0,1):
        raise ValueError('dual skills only')
    cmd = vector(command,12)
    phase,remaining,vx_slew = vector([phase,remaining,vx_slew],3)
    previous = vector(previous,16)
    omega,g,leg,dq = [vector(v,n) for v,n in zip(measurements,(3,3,12,16))]
    if abs(np.linalg.norm(g)-1) > 1e-3:
        raise ValueError('gravity must be a unit vector')
    rolling = cmd[8]==1
    if part not in ('both','planner','actor'):
        raise ValueError('unknown observation part')
    proprio=None
    if part!='actor':
        mode = 0 if rolling else (1 if cmd[5]>=cmd[7] else 2)
        angle = np.float32(2*np.pi)*phase
        proprio = np.concatenate((omega*.2,g,leg,dq*.05,previous,FLAGS[skill],[0.],
                                  FLAGS[mode]*(skill==0),[np.sin(angle),np.cos(angle),remaining],
                                  cmd[4:10],[0.]))
        proprio=vector(proprio,67)[None]
        if part=='planner':
            return proprio,None
    prefix = [omega.clip(-100,100)*.2,g.clip(-100,100)]
    suffix = [leg.clip(-100,100),dq.clip(-100,100)*.05,previous.clip(-100,100)]
    if skill==0:
        a,b,c = cmd[5:8]
        offset = np.array([b+c,a+c,a,b],dtype=np.float32)
        clocks = np.zeros(4) if rolling else np.sin(np.float32(2*np.pi)*((phase+offset)%1))
        scaled = cmd.copy()
        scaled[:4] *= [2.,2.,.25,2.]
        actor = np.concatenate((*prefix,scaled,*suffix,clocks))
    else:
        active = cmd[:3].copy()
        active[0] = vx_slew
        actor = np.concatenate((*prefix,active.clip(-100,100),*suffix))
    return proprio, vector(actor,66 if skill==0 else 53)[None]


def features_v4(measurements, previous, skill, command, phase, remaining, vx_slew, *, part='both'):
    """V4 4-skill gait3 executor snapshot (65-D proprio, 56/58/58/53-D skill actor)."""
    if skill not in (0, 1, 2, 3):
        raise ValueError('V4 requires skill in 0..3')
    cmd = vector(command, 6)
    phase, remaining, vx_slew = vector([phase, remaining, vx_slew], 3)
    previous = vector(previous, 16)
    omega, g, leg, dq = [vector(v, n) for v, n in zip(measurements, (3, 3, 12, 16))]
    if abs(np.linalg.norm(g) - 1) > 1e-3:
        raise ValueError('gravity must be a unit vector')
    if part not in ('both', 'planner', 'actor'):
        raise ValueError('unknown observation part')
    angle = np.float32(2 * np.pi) * phase
    raw_clk = np.array([np.sin(angle), np.cos(angle)], dtype=np.float32)
    proprio = None
    if part != 'actor':
        periodic = np.float32(1.0 if skill in (1, 2) else 0.0)
        proprio = np.concatenate((
            omega * np.float32(0.2),
            g,
            leg,
            dq * np.float32(0.05),
            previous,
            FLAGS4[skill],
            raw_clk * periodic,
            np.array([remaining], dtype=np.float32),
            cmd[:6],
            np.array([vx_slew, 0.0], dtype=np.float32),
        ))
        proprio = vector(proprio, 65)[None]
        if part == 'planner':
            return proprio, None
    prefix = (omega.clip(-100, 100) * np.float32(0.2), g.clip(-100, 100))
    suffix = (leg.clip(-100, 100), dq.clip(-100, 100) * np.float32(0.05), previous.clip(-100, 100))
    if skill == 0:
        actor = np.concatenate((*prefix, cmd[:6] * ROLLING_SCALES, *suffix))
    elif skill == 1:
        quiet = (np.linalg.norm(cmd[:3]) < 0.06) and (cmd[5] < 0.01)
        clk = np.zeros(2, dtype=np.float32) if quiet else raw_clk
        actor = np.concatenate((*prefix, cmd[:6] * TROT_SCALES, *suffix, clk))
    elif skill == 2:
        actor = np.concatenate((*prefix, cmd[:6] * BOUND_SCALES, *suffix, raw_clk))
    else:
        active = cmd[:3].copy()
        active[0] = vx_slew
        actor = np.concatenate((*prefix, active.clip(-100, 100), *suffix))
    return proprio, vector(actor, ACTOR_DIMS_V4[skill])[None]
