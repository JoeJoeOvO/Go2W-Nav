"""Deterministic dual-skill command decoding and history."""
import math
import numpy as np
from .observations import features, vector

F=np.float32
THRESHOLD=F(math.tanh(.4307273*math.exp(-1)))
LOW=np.array([-2,-1,-math.pi,.22,1.5,0,0,0,.5,0],dtype='f')
HIGH=np.array([2,1,math.pi,.46,4,.5,.5,.5,1,.1],dtype='f')
CENTERS=np.array([[.5,0,0],[0,0,.5]],dtype='f')


def decode(skill,u):
    u=vector(u,12).clip(-1,1)
    cmd=np.zeros(12,dtype='f')
    if skill==1:
        cmd[0]=1+F(.5)*u[0]
        cmd[2]=F(math.pi)*u[2]
    elif skill==0:
        cmd[:10]=LOW+(u[:10]+1)*(HIGH-LOW)/2
        cmd[10:]=u[10:]*F(math.pi/9)
        if u[8]>THRESHOLD:
            cmd[4:10]=[2.5,0,0,0,1,0]
        else:
            index=((cmd[5:8]-CENTERS)**2).sum(1).argmin()
            noise=u[5:8]*F(5/360)
            a,b,c=noise
            spread=np.ptp([b+c,a+c,a,b])
            noise*=min(F(1),F(10/360)/max(spread,F(1e-8)))
            cmd[5:8]=CENTERS[index]+noise
            cmd[8]=.5
    else:
        raise ValueError('unsupported skill')
    return cmd


class History:
    """Batch one, 20 ms, 0.4 s rolling hold, climb vx max 1.5."""
    def __init__(self):
        self.skill=0
        self.cmd=np.zeros(12,dtype='f')
        self.cmd[[3,4,8]]=[.34,2.5,1]
        self.previous=np.zeros(16,dtype='f')
        self.phase=self.remaining=self.slew=F(0)

    def observe(self,measured,*,part='both'):
        return features(measured,self.previous,self.skill,self.cmd,self.phase,self.remaining,self.slew,
                        part=part)

    def choose(self,result):
        skill=0 if self.remaining>1e-6 else int(result['logits'].argmax())
        head=result['climb_mean' if skill else 'gait_mean'][0]
        u=np.zeros(12,dtype='f')
        u[:len(head)]=np.tanh(head)
        self.select(skill,u)

    def select(self,skill,u):
        command=decode(skill,u)
        if skill==1:
            if self.remaining>1e-6:
                raise ValueError('Gait hold active')
            if self.skill!=1:
                self.slew=F(np.clip(self.cmd[0],-1,1.5))
        else:
            if self.remaining>1e-6:
                command[4:10]=self.cmd[4:10]
            else:
                self.remaining=F(1)
            if self.skill!=0:
                self.phase=F(0)
        self.cmd,self.skill=command,skill

    def actor(self,measured):
        self.slew+=F(np.clip(self.cmd[0]-self.slew,-.04,.04))
        return self.observe(measured,part='actor')[1]

    def advance(self,action):
        self.previous=vector(action,16).copy()
        if self.skill==0:
            inc=F(.02)*self.cmd[4]
            self.phase=(self.phase+inc)%F(1)
            self.remaining=max(self.remaining-inc,F(0))
