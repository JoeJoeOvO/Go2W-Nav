"""Binary layouts shared with the native controller and OCC receiver."""
import math
import numpy as np
from inference.observations import yaw

MS=1_000_000
DTYPE = np.dtype([('mono','<i8'), ('tick','<i8'), ('mode','u1',16),
                  ('q','<f4',16), ('dq','<f4',16), ('quat','<f4',4),
                  ('gyro','<f4',3), ('acc','<f4',3)])


ROW = np.dtype([('scan','<i8'), ('stamp','<i8'), ('arrival','<i8'),
                ('begin','<i8'), ('done','<i8'), ('pose','<f8',7),
                ('rays','<u4'), ('data','u1',(18,32,48))])


def validate(rows):
    dt=np.diff(rows['stamp'])
    if (np.any(dt<=0) or np.any(dt>=150000000) or np.any(np.diff(rows['scan'])<=0)
            or np.any(abs(rows['stamp']-rows['scan']-100000000)>8000000)
            or np.any(rows['done']<rows['begin']) or np.any(rows['begin']<rows['arrival'])
            or np.any(np.diff(rows['arrival'])<=0)):
        raise ValueError('时间不连续或配对错误')
    if (not np.isfinite(rows['pose']).all() or np.max(abs(np.linalg.norm(rows['pose'][:,3:],axis=1)-1))>.001
            or rows['rays'].min()<1 or rows['rays'].max()>3840 or rows['data'].max()>3):
        raise ValueError('网格或位姿异常')


def estimate(prev,row,now):
    """First-order estimate since scan closure. No external clock alignment assumed."""
    dt=int(row['stamp']-prev['stamp'])
    age=now-int(row['arrival'])
    # Allow asynchronous 10 Hz scan delivery + FAST-LIO latency up to 180 ms, compensated via scan_delta.
    if not 75*MS<=dt<=150*MS or not 0<=age<=180*MS or row['done']>now:
        raise ValueError('pose time')
    a,b=prev['pose'],row['pose']
    move=b[:3]-a[:3]
    turn=yaw(b[3:])-yaw(a[3:])
    turn=math.atan2(math.sin(turn),math.cos(turn))
    if np.linalg.norm(move)>.50 or abs(turn)>.60:
        raise ValueError('pose discontinuity')
    ratio=age/dt
    angle=yaw(b[3:])+turn*ratio
    return np.concatenate((b[:3]+ratio*move,(math.cos(angle/2),0.,0.,math.sin(angle/2))))


def floor_offset(first_two):
    """Diagnostic for flat starts only. Require a dominant, repeatable lower surface."""
    if len(first_two)!=2:
        raise ValueError('two initial scans required')
    hits=first_two['data'][:,:8,8:24,17:33]==3
    votes=hits.sum(axis=(2,3))
    cells=votes.argmax(axis=1)
    z=int(cells[0])
    # 0.5 to 2.1 m ahead, +/-0.8 m. Folded starts sit ~0.08-0.12 m above ground (cell 6 or 7).
    if (z!=cells[1] or z not in (2,3,4,5,6,7) or np.min(votes[:,z])<48 or
            np.any(votes[:,z]<2*np.partition(votes,-2,axis=1)[:,-2]) or
            np.any(hits[:,z].reshape(2,16,2,8).sum(axis=(1,3))<12)):
        raise ValueError('ambiguous initial floor in flat diagnostic')
    return (z+.5)*.1-.8


def goal_at(pose,dz=-.45,distance=2.):
    h=yaw(pose[3:])
    return pose[:3]+np.array([distance*math.cos(h),distance*math.sin(h),dz])
