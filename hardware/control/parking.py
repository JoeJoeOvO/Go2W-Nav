"""Prediction only. No actuator, middleware, clock, or communication interface."""
import numpy as np
from inference.observations import gravity
from inference.sequence import History

CAP=1.5
ENTRY=.5
DECEL=20


def enter_gait(h):
    if h.skill==1:
        u=np.zeros(12,dtype='f')
        u[0]=h.slew/2
        u[2]=h.cmd[2]/np.pi
        u[8]=1.
        h.select(0,u)
    if h.skill!=0:
        raise ValueError('unsupported skill')

BLEND=20


def smooth(t):
    t=min(1.,max(0.,t))
    return t*t*(3-2*t)


def terminal_command(initial,n,ticks=DECEL,neutral=True):
    target=initial.copy()
    target[:3]=0.
    if neutral:
        target[[3,10,11]]=[.34,0,0]
    u=smooth(n/ticks)
    return initial*(1-u)+target*u


def stand_prediction(raw,n,ticks=DECEL):
    return raw*(1-smooth((n-ticks)/BLEND))


class CappedHistory(History):
    cap=CAP

    def choose(self,result):
        super().choose(result)
        if self.skill==0:
            self.cmd[0]=np.clip(self.cmd[0],-self.cap,self.cap)


class Parking:
    """Latch entry once and wait for observed standstill before reporting a stop."""
    def __init__(self):
        self.radius=ENTRY
        self.ticks=DECEL
        self.cap=CAP
        self.start=self.end=self.last=None
        self.status='tracking'
        self.since=None
        self.distance=self.speed=None

    def close(self,k,why):
        if self.end is None:
            self.end=k
            self.status=why

    def prepare(self,k,h,s,rel=None,prev=None,row=None):
        if self.end is not None:
            return False
        new=k%5==0
        if new!=(rel is not None):
            raise ValueError('scan schedule')
        if new:
            self.distance=float(np.linalg.norm(rel[0,:2]))
            dt=(int(row['stamp'])-int(prev['stamp']))*1e-9
            if not .075<=dt<=.125 or not np.isfinite(self.distance):
                raise ValueError('invalid parking scan')
            self.speed=float(np.linalg.norm(row['pose'][:2]-prev['pose'][:2])/dt)
            if not np.isfinite(self.speed):
                raise ValueError('invalid observed speed')
            self.high=bool(-rel[0,2]>.18)
            if self.start is None and self.distance<=self.radius:
                if self.last!=k-1 or not self.high:
                    self.close(k,'ineligible')
                    return False
                enter_gait(h)
                self.start=k
                self.initial=h.cmd.copy()
        if self.start is not None:
            if self.last!=k-1 or h.skill or not self.high or -gravity(s['quat'])[2]<.866:
                self.close(k,'interrupted')
                return False
            n=k-self.start
            h.cmd[:]=terminal_command(self.initial,n,self.ticks)
            quiet=(n>=self.ticks+BLEND and self.distance<=.5 and self.speed<.05 and
                   np.linalg.norm(s['gyro'])<.15)
            if not quiet:
                self.since=None
            elif new:
                if self.since is None:
                    self.since=int(row['stamp'])
                if int(row['stamp'])-self.since>=500_000_000:
                    self.close(k,'observed_quiet')
                    return False
            if n>=self.ticks+100:
                self.close(k,'timeout')
                return False
            self.status='decelerating' if n<self.ticks else ('blending' if n<self.ticks+BLEND else 'holding')
        self.last=k
        return True

    def preview(self,k,raw):
        candidate=raw if self.start is None else stand_prediction(raw,k-self.start,self.ticks)
        return dict(stage=self.status,candidate=candidate.tolist(),observed_speed=self.speed)
