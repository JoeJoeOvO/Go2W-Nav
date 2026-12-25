"""Feasible per-motor intervals for a single control tick."""
import numpy as np

from control.lowlevel.draft import (
    FEEDBACK_POS_MARGIN,
    FEEDBACK_SPEED_LIMIT,
    HIGH,
    KD,
    KP,
    LOW,
    X1,
    X2,
    Y1,
    Y2,
)

MIN_TARGET=np.concatenate((LOW,-X2[12:]))
MAX_TARGET=np.concatenate((HIGH,X2[12:]))


def intervals(state,prior=None):
    """Return the feasible SDK target intervals, or None if feedback exceeds sanity bounds.

    Matching UnitreeActuator training where motor FOC saturates torque dynamically,
    commanded targets are bounded by the physical USD joint stops `[LOW, HIGH]` and
    wheel speed limits `[-X2, X2]`.
    """
    q=state['q'].astype(float)
    v=state['dq'].astype(float)
    if not np.isfinite(q).all() or not np.isfinite(v).all() or np.any(abs(v)>FEEDBACK_SPEED_LIMIT):
        return None
    if np.any(q[:12]<LOW-FEEDBACK_POS_MARGIN) or np.any(q[:12]>HIGH+FEEDBACK_POS_MARGIN):
        return None
    f=np.clip((X2-abs(v))/(X2-X1),0,1)
    low_nm=-f*np.where(v<0,Y1,Y2)
    high_nm=f*np.where(v>0,Y1,Y2)
    return MIN_TARGET.copy(),MAX_TARGET.copy(),low_nm,high_nm
