"""Go2W target conversion and screening. No publisher, device API, wire encoding or CRC."""
from typing import NamedTuple
import numpy as np

from inference.observations import SDK, DEFAULT

# SDK slots 0..15 -> policy indices, independent cross-check from the historical
# Go2W mapping. Reject a changed sensor permutation instead of guessing.
SLOTS=(1,5,9,0,4,8,3,7,11,2,6,10,13,12,15,14)
NAMES=tuple(leg+'_'+kind for leg in ('FR','FL','RR','RL')
            for kind in ('hip','thigh','calf'))+('FR_foot','FL_foot','RR_foot','RL_foot')
KP=np.array([40.]*12+[0.]*4)
KD=np.array([1.]*12+[.5]*4)
X1=np.array([15.,15.,11.]*4+[15.]*4)
X2=np.array([30.,30.,20.]*4+[30.]*4)
Y1=np.array([21.,21.,31.5]*4+[18.]*4)
Y2=np.array([23.5,23.5,35.]*4+[23.5]*4)
# Soft mechanical stop & dynamic swing/rebound encoder sanity margins.
FEEDBACK_POS_MARGIN=0.18
FEEDBACK_SPEED_LIMIT=np.array([66.,66.,44.]*4+[120.]*4)
LOW=np.deg2rad([-60.0001335,-90.,-155.9992218]*2+[-60.0001335,-30.0000668,-155.9992218]*2)
HIGH=np.deg2rad([60.0001335,200.0023651,-48.0001068]*2+[60.0001335,260.0025024,-48.0001068]*2)


class MotorFields(NamedTuple):
    q: float
    dq: float
    kp: float
    kd: float
    tau: float


class Draft(NamedTuple):
    # Mode, header, CRC, and unused slots deliberately have no transport values.
    motor_cmd: tuple
    rejected: tuple
    pd_nm: tuple
    leg_error: float
    wheel_peak: float

    @property
    def sendable(self):
        return False


def check_mapping():
    if not np.array_equal(np.argsort(SDK),SLOTS) or not np.array_equal(
            SDK,np.argsort(SLOTS)) or not np.array_equal(
            DEFAULT,np.array([0.]*4+[.8]*4+[-1.5]*4,dtype='f')):
        raise ValueError('observation contract changed')


def vector(x):
    a=np.asarray(x)
    if a.dtype.kind not in 'ifu' or a.shape!=(16,) or not np.isfinite(a).all():
        raise ValueError('expected 16 finite numeric fields')
    if np.max(np.abs(a.astype(float)))>np.finfo('f').max/16:
        raise ValueError('outside float32 range')
    return a.astype('f')


def targets(action):
    check_mapping()
    raw=vector(action)
    q=np.zeros(16,dtype='f')
    dq=q.copy()
    q[:12]=(DEFAULT+.25*raw[:12])[list(SLOTS[:12])]
    dq[12:]=10*raw[list(SLOTS[12:])]
    return q,dq


def draft(action,state,at_ns,*,finish_ms=0.,previous=None):
    """Return a non-transmittable diagnostic. The caller supplies monotonic sample time."""
    if not isinstance(at_ns,(int,np.integer)) or not np.isfinite(finish_ms) or finish_ms<0:
        raise ValueError('invalid timing')
    age=int(at_ns)-int(state['mono'])
    if not 0<=age<=20_000_000:
        raise ValueError('stale/future state')
    if np.shape(state['mode'])!=(16,) or np.any(np.asarray(state['mode'])!=1):
        raise ValueError('unexpected state mode')
    q,dq=targets(action)
    measured=vector(state['q'])
    velocity=vector(state['dq'])
    tau=KP*(q-measured)+KD*(dq-velocity)
    limit=np.where(tau*velocity>0,Y1,Y2)*np.clip((X2-abs(velocity))/(X2-X1),0,1)
    issues=[]
    for name,condition in (
            ('usd_position',(q[:12]<LOW)|(q[:12]>HIGH)),
            ('feedback_position',(measured[:12]<LOW-FEEDBACK_POS_MARGIN)|(measured[:12]>HIGH+FEEDBACK_POS_MARGIN)),
            ('wheel_speed',abs(dq)>X2),
            ('feedback_speed',abs(velocity)>FEEDBACK_SPEED_LIMIT),
            ('sim_pd_envelope',abs(tau)>limit)):
        issues.extend((name,int(k)) for k in np.flatnonzero(condition))
    if previous is not None:
        old=np.array([m.q for m in previous.motor_cmd[:12]])
        issues.extend(('target_step',int(k)) for k in np.flatnonzero(abs(q[:12]-old)>.02*X2[:12]))
    if finish_ms>=20:
        issues.append(('deadline',-1))
    fields=tuple(MotorFields(float(q[i]),float(dq[i]),float(KP[i]),float(KD[i]),0.)
                 for i in range(16))+(None,)*4
    return Draft(fields,tuple(issues),tuple(tau),float(np.max(abs(q[:12]-measured[:12]))),
                 float(np.max(abs(dq[12:]))))
