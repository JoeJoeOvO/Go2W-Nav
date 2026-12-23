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


def intervals(state,prior,*,strict_envelope=True):
    """Return the feasible SDK intervals, or None if feedback or bounds conflict.

    In multi-terrain parkour mode (`strict_envelope=False`, matching UnitreeActuator
    training where motor FOC saturates torque dynamically), commanded targets are
    bounded by the physical USD joint stops `[LOW, HIGH]` and wheel speed limits
    `[-X2, X2]`. Setting `strict_envelope=True` enables the conservative flat-trial
    single-tick PD torque + slew intersection.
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
    if not strict_envelope:
        return MIN_TARGET.copy(),MAX_TARGET.copy(),low_nm,high_nm
    if np.any(abs(v)>X2) or np.any(q[:12]<LOW) or np.any(q[:12]>HIGH):
        return None
    lo=np.concatenate((q[:12]+(low_nm[:12]+KD[:12]*v[:12])/KP[:12],v[12:]+low_nm[12:]/KD[12:]))
    hi=np.concatenate((q[:12]+(high_nm[:12]+KD[:12]*v[:12])/KP[:12],v[12:]+high_nm[12:]/KD[12:]))
    lo=np.maximum(lo,MIN_TARGET)
    hi=np.minimum(hi,MAX_TARGET)
    last=q[:12] if prior is None else prior[:12]
    lo[:12]=np.maximum(lo[:12],last-.02*X2[:12])
    hi[:12]=np.minimum(hi[:12],last+.02*X2[:12])
    if np.any(lo>hi):
        return None
    return lo,hi,low_nm,high_nm
