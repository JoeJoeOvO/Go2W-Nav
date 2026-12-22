"""Feasible per-motor intervals for a single control tick."""
import numpy as np

from control.lowlevel.draft import HIGH, LOW, KD, KP, X1, X2, Y1, Y2

MIN_TARGET=np.concatenate((LOW,-X2[12:]))
MAX_TARGET=np.concatenate((HIGH,X2[12:]))


def intervals(state,prior):
    """Return the feasible SDK intervals, or None if feedback or bounds conflict."""
    q=state['q'].astype(float)
    v=state['dq'].astype(float)
    if not np.isfinite(q).all() or not np.isfinite(v).all() or np.any(abs(v)>X2):
        return None
    if np.any(q[:12]<LOW) or np.any(q[:12]>HIGH):
        return None
    # Negative and positive torques have distinct motoring/braking envelopes.
    f=np.clip((X2-abs(v))/(X2-X1),0,1)
    low_nm=-f*np.where(v<0,Y1,Y2)
    high_nm=f*np.where(v>0,Y1,Y2)
    lo=np.concatenate((q[:12]+(low_nm[:12]+KD[:12]*v[:12])/KP[:12],v[12:]+low_nm[12:]/KD[12:]))
    hi=np.concatenate((q[:12]+(high_nm[:12]+KD[:12]*v[:12])/KP[:12],v[12:]+high_nm[12:]/KD[12:]))
    lo=np.maximum(lo,MIN_TARGET)
    hi=np.minimum(hi,MAX_TARGET)
    # Only the very first frame uses feedback as the position anchor.
    last=q[:12] if prior is None else prior[:12]
    lo[:12]=np.maximum(lo[:12],last-.02*X2[:12])
    hi[:12]=np.minimum(hi[:12],last+.02*X2[:12])
    if np.any(lo>hi):
        return None
    return lo,hi,low_nm,high_nm
