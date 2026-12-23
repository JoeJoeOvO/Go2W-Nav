"""Reject unsafe attitudes and require quiet feedback on entry."""
import math
import numpy as np

from inference.observations import DEFAULT, SDK, gravity
from control.lowlevel.draft import vector


def posture(state, *, max_tilt_deg=72.0, max_gyro=14.0):
    g=gravity(state['quat'])
    q=vector(state['q'])[SDK]
    dq=vector(state['dq'])
    gyro=np.asarray(state['gyro'])
    if gyro.shape!=(3,) or not np.isfinite(gyro).all():
        raise ValueError('invalid gyro')
    if -g[2]<math.cos(math.radians(max_tilt_deg)) or np.linalg.norm(gyro)>max_gyro:
        raise ValueError('attitude')
    return (-g[2]>=math.cos(math.radians(10)) and np.linalg.norm(gyro)<.15 and
            np.max(abs(q[:12]-DEFAULT))<=.35 and np.max(abs(dq))<=.4)
