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
    require(hasattr(lib,'slot_configure'),'missing slot_configure ABI')
    lib.slot_configure.argtypes=[ct.c_int]
    lib.slot_configure.restype=ct.c_int
    lib.slot_poll.argtypes=[ct.c_int64,ct.c_int64,ct.c_void_p,ct.POINTER(ct.c_int64)]
    lib.slot_reply.argtypes=[ct.c_uint,ct.c_void_p,ct.c_int]
    lib.slot_veto.restype=None
    return lib


def checked_components(slot_folder,trt_package=None,*,adapter_file=None):
    slot_path=Path(slot_folder)
    adapter_path=Path(__file__ if adapter_file is None else adapter_file)
    require(adapter_path.is_absolute() and not adapter_path.is_symlink() and
            adapter_path.resolve()==adapter_path,'adapter path')
    adapter_dir=adapter_path.parent
    comp=adapter_dir/'components'
    uid=os.geteuid()
    require(not adapter_dir.is_symlink() and adapter_dir.resolve()==adapter_dir and
            adapter_dir.stat().st_uid==uid,'adapter directory')
    require(comp.is_file() and not comp.is_symlink() and comp.stat().st_uid==uid,
            'missing components manifest')
    lines=comp.read_text().splitlines()
    require(len(lines)==3,'components manifest format')
    ctrl_dir,expected_slot,expected_trt=[Path(x) for x in lines]
    require(ctrl_dir==HERE and slot_path==expected_slot,'component version mismatch')
    if trt_package is not None:
        require(Path(trt_package)==expected_trt,'inference package mismatch')
    return expected_trt


def service(lib,policy,stream,*,parkour_mode=False):
    # Never hold the servo mutex during inference. Hardware deadlines are
    # checked again in the C++ process, independent of this loop's scheduling.
    require(DTYPE.itemsize==200,'feedback ABI')
    require(hasattr(lib,'slot_configure') and
            lib.slot_configure(1 if parkour_mode else 0)==0,
            'slot configuration rejected')
    state=np.zeros(1,dtype=DTYPE)
    info=(ct.c_int64*5)()
    last=0
    previous=None
    pool=ThreadPoolExecutor(max_workers=1)
    worker=None
    try:
        while worker is None or not worker.done():
            stream.receive()
            now=time.monotonic_ns()
            require(stream.fresh(now),'sensor stream lost')
            b=stream.rows[-1]
            token=lib.slot_poll(int(b['arrival']),int(b['done']),state.ctypes.data,info)
            if token<0:break
            if worker is None:
                worker=pool.submit(lib.slot_run)
            phase,stage,k,end,issued_grid=info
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
            if k%5==0:
                rows=(stream.pair_for(int(issued_grid))
                      if hasattr(stream,'pair_for') else stream.rows.copy())
                require(int(rows[-1]['done'])==int(issued_grid),'token scan mismatch')
            else:
                rows=None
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
        if worker is not None and not worker.done():
            try:
                worker.result(timeout=5)
            except BaseException:
                pass
        raise
    finally:
        if worker is not None and not worker.done():
            worker.cancel()
        pool.shutdown(wait=(worker is not None and worker.done()))


def _resolve_shadow_lock():
    for candidate in (
        HERE.parent/'localization/run/shadow.lock',
        HERE.parent/'perception/localization/run/shadow.lock',
    ):
        if candidate.exists():
            return candidate
    return HERE.parent/'localization/run/shadow.lock'


def run_once(folder,host,lidar,*,trt_package=None,site_confirmed=False,allow_zero_once=False,adapter_file=None):
    """Motor-capable. Only after explicit operator confirmation for one supported trial."""
    require(site_confirmed is True and os.isatty(0),'confirmed attended trial only')
    bound_trt=checked_components(folder,trt_package=trt_package,adapter_file=adapter_file)
    with _resolve_shadow_lock().open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        lib=checked_slot(folder)
        with verified_models(bound_trt,backend='trt',planner_name='mixed',require_orin_package=True) as nets,live(
                host,lidar,allow_zero_once=allow_zero_once,diagnostic=False) as stream:
            stream.wait()
            policy=Policy(
                nets,
                goal_at(stream.rows[-1]['pose'],floor_offset(stream.rows),distance=1.0),
                cap=1.5,
                startup_ramp_steps=50,
                strict_envelope=True,
                check_elevation=True,
            )
            enabled=gc.isenabled()
            gc.disable()
            try:
                return service(lib,policy,stream,parkour_mode=False)
            finally:
                if enabled:gc.enable()
