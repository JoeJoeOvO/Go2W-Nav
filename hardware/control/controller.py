"""One supervised Mixed policy, with the Gait and Climb actors."""
import numpy as np

from inference.observations import feedback, geometry, vector
from control.lowlevel.condition import condition, physical
from control.parking import CappedHistory, Parking
from perception.frames import ROW, estimate, validate


class Inhibit(RuntimeError):
    pass


def require(ok, why):
    if not ok:
        raise Inhibit(why)


def planner_grid(grid):
    # Write the two binary masks directly to the contiguous FP32 network input.
    if grid.shape!=(18,32,48) or grid.dtype!=np.uint8:
        raise ValueError('unexpected packed OCC')
    occ=np.empty((1,2,18,32,48),dtype=np.float32)
    np.greater_equal(grid,2,out=occ[0,0])
    np.greater_equal(grid,1,out=occ[0,1])
    return occ


def step(history,nets,model,state,decision=None):
    m=feedback(state['q'],state['dq'],state['gyro'],state['quat'])
    if decision is not None:
        grid,rel,delta=decision
        result=nets[model].infer(dict(occ=planner_grid(grid),
            proprio=history.observe(m,part='planner')[0],goal=rel,scan_delta=delta))
        history.choose(result)
    actor=history.actor(m)
    raw=nets[('gait','climb')[history.skill]].infer(dict(obs=actor))['action'][0]
    history.advance(raw)
    return raw


class Policy:
    def __init__(self,nets,goal):
        self.nets=nets
        self.goal=vector(goal,3).copy()
        self.h=CappedHistory()
        self.park=Parking()
        self.h.cap=self.park.cap
        self.k=self.stamp=0
        self.previous=None

    def predict(self,s,now,rows):
        k=self.k
        inp=rel=a=b=None
        if k%5==0:
            require(rows.dtype==ROW and rows.shape==(2,),'OCC layout')
            validate(rows)
            a,b=rows
            require(self.stamp==0 or int(a['stamp'])==self.stamp,'skipped or repeated scan')
            self.stamp=int(b['stamp'])
            pose=estimate(a,b,now)
            rel,delta=geometry(self.goal,pose,b['pose'])
            inp=b['data'],rel,delta
        if not self.park.prepare(k,self.h,s,rel,a,b):
            require(self.park.status=='observed_quiet',self.park.status)
            return None
        raw=step(self.h,self.nets,'mixed',s,inp if self.park.start is None else None)
        require(np.isfinite(raw).all() and np.isfinite(self.h.cmd).all()
                and abs(self.h.cmd[0])<=1.50001,'policy output')
        action=np.asarray(self.park.preview(k,raw)['candidate'])*min(1.,(k+1)/50.)
        self.previous=condition(action,s,now,previous=self.previous)
        self.k+=1
        return physical(self.previous)
