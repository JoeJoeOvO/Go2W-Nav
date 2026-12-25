"""Condition and recheck policy targets before the native handoff."""
import math
import numpy as np

from inference.observations import DEFAULT, SDK
from control.lowlevel.bounds import intervals
from control.lowlevel.draft import draft, vector
from safety.guard import posture


def physical(result):
    return np.array([m.q if i<12 else m.dq for i,m in enumerate(result.motor_cmd[:16])])


def condition(action,state,at_ns,*,previous=None,finish_ms=0.,scheduled_ns=None):
    return condition_pair(action,state,at_ns,previous=previous,finish_ms=finish_ms,
                          scheduled_ns=scheduled_ns)[1]


def condition_pair(action,state,at_ns,*,previous=None,finish_ms=0.,scheduled_ns=None):
    """Keep every feasible component bit-exact. Raise on bad input or failed recheck.

    previous must be the preceding rechecked draft, never the raw prediction.
    This operation does not modify the actor or the observation history.
    """
    raw=vector(action)
    hard_reject={'feedback_position','feedback_speed','deadline'}
    if previous is not None and any(r in hard_reject for r,_ in previous.rejected):
        raise ValueError('invalid predecessor')
    proposal=draft(raw,state,at_ns,finish_ms=finish_ms,previous=previous)
    due=int(at_ns) if scheduled_ns is None else int(scheduled_ns)
    finished=due+math.ceil(finish_ms*1e6)
    if not due<=at_ns<=finished or finished-due>=20_000_000:
        raise ValueError('invalid scheduling')
    if finished-int(state['mono'])>20_000_000:
        raise ValueError('expired feedback at finish')
    quiet=posture(state)
    if previous is None and not quiet:
        raise ValueError('start requires stationary standing feedback')
    adjustable={'usd_position','wheel_speed'}
    if any(reason not in adjustable for reason,_ in proposal.rejected):
        raise ValueError('non-adjustable feedback or timing failure')
    prior=None if previous is None else physical(previous)
    limits=intervals(state,prior)
    if limits is None:
        raise ValueError('infeasible target')
    lo,hi=limits[:2]
    request=physical(proposal)
    change=(request<lo)|(request>hi)
    for reason,i in proposal.rejected:
        if reason in adjustable:
            change[i]=True
    if not change.any():
        return proposal,proposal
    # Round-trip through float32 and the actual 0.25 / 10 decoder. A double
    # precision projection exactly on a joint stop can round outside again.
    pad=4*np.finfo('f').eps*np.maximum(1.,np.maximum(abs(lo),abs(hi)))
    pad=np.minimum(pad,(hi-lo)*.5)
    bounded=np.clip(request,lo+pad,hi-pad)[SDK]
    corrected=np.r_[(bounded[:12]-DEFAULT)/.25,bounded[12:]/10].astype('f')
    raw[change[SDK]]=corrected[change[SDK]]
    checked=draft(raw,state,at_ns,finish_ms=finish_ms,previous=previous)
    actual=physical(checked)
    if any(r in adjustable or r in hard_reject for r,_ in checked.rejected) or (actual<lo).any() or (actual>hi).any():
        raise ValueError('float32 verification failed')
    return proposal,checked
