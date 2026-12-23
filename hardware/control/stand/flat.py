"""Single-use supported trial adapter. No takeover, RPC or writer in Python.

The optional native build owns the original stand program's handshake, F1
and emergency stop. The inference worker can only answer a fresh request.
There is no automatic run on import or on service/host startup.
"""
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import fcntl
import gc
import hashlib
from pathlib import Path
import os
import time
import numpy as np

from control.controller import Policy,require
from control.model import verified_models
from control.stream import live,HERE,MS
from perception.frames import DTYPE, floor_offset, goal_at


def checked_slot(folder):
    folder=Path(folder)
    require(folder.is_absolute() and folder.resolve()==folder and folder.parent==HERE.parent,
            'slot directory')
    files=(folder/'sources.sha256').read_bytes()
    require(folder.name=='insert-'+hashlib.sha256(files).hexdigest()[:16],'slot sources')
    for item in files.decode('ascii').splitlines():
        digest,name=item.split('  ')
        src=folder/name
        require(folder in src.resolve().parents and not src.is_symlink() and
                hashlib.sha256(src.read_bytes()).hexdigest()==digest,'source mismatch')
    so=folder/'slot.so'
    require(not so.is_symlink() and so.is_file() and
            hashlib.sha256(so.read_bytes()).hexdigest()+'  slot.so\n'==
            (folder/'slot.sha256').read_text(),'slot digest')
    lib=ct.CDLL(str(so))
    lib.slot_poll.argtypes=[ct.c_int64,ct.c_int64,ct.c_void_p,ct.POINTER(ct.c_int64)]
    lib.slot_reply.argtypes=[ct.c_uint,ct.c_void_p,ct.c_int]
    lib.slot_veto.restype=None
    return lib


def service(lib,policy,stream):
    # Never hold the servo mutex during inference. Hardware deadlines are
    # checked again in the C++ process, independent of this loop's scheduling.
    require(DTYPE.itemsize==200,'feedback ABI')
    state=np.zeros(1,dtype=DTYPE)
    info=(ct.c_int64*4)()
    last=0
    previous=None
    with ThreadPoolExecutor(max_workers=1) as pool:
        worker=None
        try:
            while worker is None or not worker.done():
                now=time.monotonic_ns()
                stream.receive(now)
                require(stream.fresh(now),'sensor stream lost')
                b=stream.rows[-1]
                token=lib.slot_poll(int(b['arrival']),int(b['done']),state.ctypes.data,info)
                if token<0:break
                if worker is None:
                    worker=pool.submit(lib.slot_run)
                phase,stage,k,end=info
                if previous!=(phase,stage):
                    print('gate',phase,'segment',stage,'step',k,flush=True)
                    previous=phase,stage
                if not token:
                    time.sleep(.00035)
                    continue
                require(stage==3 and token==last+1 and k==policy.k,'decision sequence')
                last=token
                t=time.monotonic_ns()
                # The native deadline is capped by both the policy period
                # and the original feedback timestamp, even after a new tick.
                require(t<end and 0<=t-int(state[0]['mono'])<20*MS,'feedback deadline')
                rows=stream.rows.copy() if k%5==0 else None
                proposal=policy.predict(state[0],t,rows)
                stopped=proposal is None
                if stopped:
                    require(policy.park.status=='observed_quiet','unconfirmed parking')
                    values=None
                else:
                    target=np.ascontiguousarray(proposal,dtype=np.float32)
                    require(target.shape==(16,) and np.isfinite(target).all(),'bad policy output')
                    values=target.ctypes.data
                require(time.monotonic_ns()<end and
                        lib.slot_reply(token,values,int(stopped))==0,'target refused')
            require(worker is not None and worker.result(timeout=5)==0,'supported trial stopped')
            return {'decisions':last,'parking':policy.park.status if last else 'not_started',
                    'zero_crc_packets':stream.zeros}
        except BaseException:
            lib.slot_veto()
            raise


def run_once(folder,host,lidar,*,site_confirmed=False,allow_zero_once=False):
    """Motor-capable. Only after explicit operator confirmation for one supported trial."""
    require(site_confirmed is True and os.isatty(0),'confirmed attended trial only')
    with (HERE.parent/'localization/run/shadow.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        lib=checked_slot(folder)
        with verified_models() as nets,live(host,lidar,allow_zero_once=allow_zero_once,
                                             diagnostic=False) as stream:
            stream.wait()
            policy=Policy(nets,goal_at(stream.rows[-1]['pose'],floor_offset(stream.rows),distance=1.0))
            enabled=gc.isenabled()
            gc.disable()
            try:
                return service(lib,policy,stream)
            finally:
                if enabled:gc.enable()
