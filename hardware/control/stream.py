"""Private, single-session live sensor link. No command protocol."""
from collections import deque
from contextlib import contextmanager
import os
from pathlib import Path
import signal
import socket
import struct
import subprocess
import time

import numpy as np

from perception.frames import ROW, estimate, validate

MS=1000000
HEADER=struct.Struct('<5Q')
MAGIC=0x314b4e494c574732
HERE=Path(__file__).resolve().parents[1]


def has_current_returns(row,*,allow_pitched_parkour=False):
    if int(row['rays'])<1:
        return False
    if bool(np.any(row['data']==3)):
        return True
    if not allow_pitched_parkour:
        return False
    # In explicit parkour mode, steep climbing pitch (>42 deg) or standing at the drop-off edge of an
    # elevated summit (root_z >= 0.75 m, placing ground z=0 below the -0.8 m OCC crop floor) can put
    # live ray endpoints outside the local crop while live rays still carve free space (1) alongside
    # <8 m keyframe obstacle occupancy (2). Far-only/empty scans (no 2 or 3) are always rejected.
    w,x,y,z=[float(v) for v in row['pose'][3:]]
    cos_tilt=w*w-x*x-y*y+z*z
    elevated_or_pitched=(cos_tilt<=0.743 or float(row['pose'][2])>=0.75)
    return (elevated_or_pitched and int(row['rays'])>=64 and
            bool(np.any(row['data']==1)) and bool(np.any(row['data']==2)))


class Stream:
    def __init__(self,link,*,allow_zero_once=False):
        self.link=link
        self.allow_zero=allow_zero_once is True
        self.count=self.cloud=self.zeros=self.imu=0
        self.rows=np.zeros(2,dtype=ROW)
        self._pairs=deque(maxlen=8)
        self.fault=None
        self.closed=False

    def receive(self,now=None):
        if self.closed or self.fault:
            raise ValueError(self.fault or 'sensor link closed')
        try:
            try:
                raw=self.link.recv(HEADER.size+ROW.itemsize+1,socket.MSG_DONTWAIT)
            except BlockingIOError:
                return False
            if not raw:
                self.closed=True
                raise EOFError('OCC link ended')
            # Sample verification clock AFTER recv() completes so a scan finalized between poll and recv never appears in the future.
            check_now=time.monotonic_ns() if now is None else int(now)
            self.accept(raw,check_now)
            return True
        except Exception as exc:
            self.fault=str(exc) or 'bad live scan'
            raise

    def accept(self,raw,now):
        if len(raw)!=HEADER.size+ROW.itemsize:
            raise ValueError('partial or oversized live scan')
        magic,n,c,z,i=HEADER.unpack_from(raw)
        if magic!=MAGIC or n!=self.count+1 or c<190 or i<180 or z>c or (z and not self.allow_zero):
            raise ValueError('source, sequence or CRC policy')
        row=np.frombuffer(raw,dtype=ROW,offset=HEADER.size)[0]
        if not 0<int(row['arrival'])<=int(row['done'])<=now or now-int(row['arrival'])>=200*MS:
            raise ValueError('stale scan')
        if not has_current_returns(row):
            raise ValueError('missing current returns')
        if self.count:
            dc=c-self.cloud
            if not (150<=dc<=260 and 0<=z-self.zeros<=dc and 10<=i-self.imu<=32):
                raise ValueError('scan %d: cloud delta %d, zero delta %d, IMU delta %d'%(
                    n,dc,z-self.zeros,i-self.imu))
            if row['done']<=self.rows[-1]['done']:
                raise ValueError('grid time reversal')
        self.rows[0]=self.rows[1]
        self.rows[1]=row
        validate(self.rows if self.count else self.rows[1:])
        if self.count:
            estimate(*self.rows,now)
            self._pairs.append((int(row['done']),self.rows.copy()))
        self.count,self.cloud,self.zeros,self.imu=n,c,z,i

    def pair_for(self,done_ns):
        target=int(done_ns)
        for grid_ns,pair in reversed(self._pairs):
            if grid_ns==target:
                return pair.copy()
        if self.count>=2 and int(self.rows[-1]['done'])==target:
            return self.rows.copy()
        raise ValueError('missing scan snapshot for issued token')

    def fresh(self,now):
        return (not self.fault and not self.closed and self.count>=2 and
                0<=now-int(self.rows[-1]['arrival'])<200*MS)

    def wait(self,timeout=20):
        import select
        end=time.monotonic()+timeout
        while self.count<2:
            if not select.select([self.link],[],[],max(0,end-time.monotonic()))[0]:
                raise TimeoutError('sensor start')
            self.receive()


@contextmanager
def live(host,lidar,*,allow_zero_once=False,diagnostic=True,extended_ready=False):
    # Only pass one private FD. No listener, no log file as a source.
    rx,tx=socket.socketpair(socket.AF_UNIX,socket.SOCK_SEQPACKET)
    with rx,tx:
        # Avoid the recorder's FD 9 (lock).
        import fcntl
        fd=fcntl.fcntl(tx,fcntl.F_DUPFD_CLOEXEC,12)
        env=dict(PATH='/usr/bin:/bin',LANG='C.UTF-8',OCC_LINK_FD=str(fd),
                 OCC_ZERO_ONCE='1' if allow_zero_once is True else '0')
        try:
            runner=HERE/'occ_onboard/run.bash'
            if not runner.is_file():
                runner=HERE/'perception/occ_onboard/run.bash'
            # Covers initialization, up to 345 s of control and stream teardown.
            seconds='12' if diagnostic else ('390' if extended_ready else '180')
            cmd=['bash',str(runner),'static_diagnostic',host,lidar,'once',seconds]
            process=subprocess.Popen(cmd,env=env,pass_fds=(fd,),start_new_session=True,
                                     stdin=subprocess.DEVNULL)
        finally:
            os.close(fd)
        tx.close()
        try:
            yield Stream(rx,allow_zero_once=allow_zero_once)
            if diagnostic:
                if process.wait(timeout=10)!=0:
                    raise RuntimeError('sensor process failed')
        finally:
            if process.poll() is None:
                os.killpg(process.pid,signal.SIGTERM)
                try:
                    process.wait(timeout=6)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid,signal.SIGKILL)
                    process.wait()
