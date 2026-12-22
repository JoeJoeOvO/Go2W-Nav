"""Private, single-session live sensor link. No command protocol."""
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


class Stream:
    def __init__(self,link,*,allow_zero_once=False):
        self.link=link
        self.allow_zero=allow_zero_once is True
        self.count=self.cloud=self.zeros=self.imu=0
        self.rows=np.zeros(2,dtype=ROW)
        self.fault=None
        self.closed=False

    def receive(self,now):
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
            self.accept(raw,now)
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
        if not np.any(row['data']==3):
            raise ValueError('missing current returns')
        if self.count:
            dc=c-self.cloud
            if not (195<=dc<=220 and 0<=z-self.zeros<=dc and 14<=i-self.imu<=26):
                raise ValueError('scan %d: cloud delta %d, zero delta %d, IMU delta %d'%(
                    n,dc,z-self.zeros,i-self.imu))
            if row['done']<=self.rows[-1]['done']:
                raise ValueError('grid time reversal')
        self.rows[0]=self.rows[1]
        self.rows[1]=row
        validate(self.rows if self.count else self.rows[1:])
        if self.count:
            estimate(*self.rows,now)
        self.count,self.cloud,self.zeros,self.imu=n,c,z,i

    def fresh(self,now):
        return (not self.fault and not self.closed and self.count>=2 and
                0<=now-int(self.rows[-1]['arrival'])<200*MS)

    def wait(self,timeout=20):
        import select
        end=time.monotonic()+timeout
        while self.count<2:
            if not select.select([self.link],[],[],max(0,end-time.monotonic()))[0]:
                raise TimeoutError('sensor start')
            self.receive(time.monotonic_ns())


@contextmanager
def live(host,lidar,*,allow_zero_once=False,diagnostic=True):
    # Only pass one private FD. No listener, no log file as a source.
    rx,tx=socket.socketpair(socket.AF_UNIX,socket.SOCK_SEQPACKET)
    with rx,tx:
        # Avoid the recorder's FD 9 (lock).
        import fcntl
        fd=fcntl.fcntl(tx,fcntl.F_DUPFD_CLOEXEC,12)
        env=dict(PATH='/usr/bin:/bin',LANG='C.UTF-8',OCC_LINK_FD=str(fd),
                 OCC_ZERO_ONCE='1' if allow_zero_once is True else '0')
        try:
            cmd=['bash',str(HERE/'occ_onboard/run.bash'),'static_diagnostic',
                 host,lidar,'once','12' if diagnostic else '180']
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
