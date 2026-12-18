"""Summarize private FAST-LIO poses. No ROS, no motor commands."""
from pathlib import Path
import csv
import math
import sys


def percentile(xs, p):
    return sorted(xs)[max(0, math.ceil(len(xs)*p)-1)]


def norm(x):
    return math.sqrt(sum(a*a for a in x))


def distance(x,y):
    return norm([a-b for a,b in zip(x,y)])


def angle(x,y):
    dot = abs(sum(a*b for a,b in zip(x,y)))/(norm(x)*norm(y))
    return math.degrees(2*math.acos(min(1.,dot)))


def product(a,b):
    w,x,y,z=a
    v,i,j,k=b
    return (w*v-x*i-y*j-z*k, w*i+x*v+y*k-z*j, w*j+y*v+z*i-x*k, w*k+z*v+x*j-y*i)


def conjugate(q):
    return (q[0],-q[1],-q[2],-q[3])


def rotate(q, vector):
    return product(product(q,(0.,*vector)),conjugate(q))[1:]


def legacy_origin(p,q):
    # Only for walk01 handPreset: base = lidar optical origin.
    offset=rotate(q,(-.011,-.02329,.04412))
    return [a+b for a,b in zip(p,offset)]


def audit(lines, reference=None):
    samples=[]
    for line in lines:
        if not line.startswith('POSE '):
            continue
        _,stamp,recv,*data=line.split()
        v=list(map(float,data))
        if len(v)!=7 or not all(map(math.isfinite,v)) or abs(norm(v[3:])-1)>.001:
            raise ValueError('invalid pose')
        samples.append((int(stamp),int(recv),v[:3],v[3:]))
    if len(samples)<6:
        raise ValueError('too few poses')
    for idx,label in enumerate(('雷达时间','Orin 接收')):
        dt=[(b[idx]-a[idx])*1e-6 for a,b in zip(samples,samples[1:])]
        if min(dt)<=0:
            raise ValueError('non-increasing time')
        print('%s %d 帧，%.2f Hz，间隔中位/P95/最大 %.2f/%.2f/%.2f ms，超过 150 ms %d 次' %
              (label,len(samples),1000*len(dt)/sum(dt),percentile(dt,.5),percentile(dt,.95),
               max(dt),sum(t>150 for t in dt)))
    first=samples[0]
    pos=[distance(r[2],first[2]) for r in samples]
    rot=[angle(r[3],first[3]) for r in samples]
    print('相对首帧位置变化最大/末值 %.5f/%.5f m，姿态变化最大/末值 %.4f/%.4f 度' %
          (max(pos),pos[-1],max(rot),rot[-1]))
    if reference is not None:
        rows=[(int(r['stamp_ns']),[float(r[k]) for k in ('x','y','z')],
               [float(r[k]) for k in ('qw','qx','qy','qz')]) for r in reference]
        errors=[]
        alignment=None
        for stamp,_,p,q in samples:
            t,u,v=min(rows,key=lambda r:abs(stamp-r[0]))
            if abs(t-stamp)<=1000000:
                optical=legacy_origin(p,q)
                if alignment is None:
                    alignment=product(v,conjugate(q))
                    offset=[a-b for a,b in zip(u,rotate(alignment,optical))]
                aligned=[a+b for a,b in zip(offset,rotate(alignment,optical))]
                errors.append((distance(aligned,u),angle(product(alignment,q),v)))
        print('历史输出最近时间 ±1 ms 配对 %d/%d，参考共 %d 条' % (len(errors),len(samples),len(rows)))
        if errors:
            pos,rot=zip(*errors)
            print('首对配准后对历史手持记录的位置差 中位/P95/最大 %.5f/%.5f/%.5f m，姿态差 P95 %.4f 度' %
                  (percentile(pos,.5),percentile(pos,.95),max(pos),percentile(rot,.95)))
        if len(errors)<.95*len(rows):
            raise ValueError('insufficient archive coverage')
    return len(samples)


if __name__=='__main__':
    with Path(sys.argv[1]).open() as log:
        if len(sys.argv)==3:
            with Path(sys.argv[2]).open() as f:
                audit(log,csv.DictReader(f))
        else:
            audit(log)
