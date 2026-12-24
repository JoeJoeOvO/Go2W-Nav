"""One round of an attended loop. No takeover, RPC or writer in Python.

The optional native build owns the original stand program's handshake, F1
and emergency stop. The inference worker can only answer a fresh request.
There is no automatic run on import or on service/host startup.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import ctypes as ct
import fcntl
import gc
import hashlib
from pathlib import Path
import os
import time
import numpy as np

from control.controller import Policy,require,skill_tag
from control.model import verified_models
from control.stream import live,HERE,MS
from perception.frames import DTYPE, floor_offset, goal_at

REMOTE_GOAL_M=3.0


class StandbyEnded(Exception):
    """Loop standby ended before making any request to the factory controller."""

HANDOFF_ERRORS={
    2:'会话不可用或已使用',40:'SDK 异常',
    320:'L2+B 停止',321:'时钟倒退',322:'设备计数倒退',323:'反馈中断',
    324:'同一反馈计数的按键不一致',325:'确认过期',326:'确认后再次按键',
    330:'遥控器数据无效',331:'摇杆未回中',332:'其他按键输入',
    333:'未趴稳',334:'电量异常',335:'电机状态异常',336:'惯导异常',337:'运动状态异常',
    340:'主机停止',341:'原厂状态报错',342:'原厂模式不符',343:'步态未停止',
    344:'原厂状态缺失或过期',345:'原厂指令过期',346:'检测到其他指令',347:'原厂状态重新出现',
    350:'原厂模式查询未通过',351:'原厂写入端数量异常',
    360:'未满足正常交还条件',362:'未确认控制权空闲',
    363:'仍有指令写入端',364:'交还前反馈过期',365:'恢复原厂请求未确认',
    366:'恢复后原厂模式未确认',367:'恢复后写入端数量异常',
}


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
    require(hasattr(lib,'slot_reply_tagged'),'missing slot_reply_tagged ABI, rebuild slot.so')
    lib.slot_reply_tagged.argtypes=[ct.c_uint,ct.c_void_p,ct.c_int,ct.c_uint]
    lib.slot_reply_tagged.restype=ct.c_int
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
                    lib.slot_reply_tagged(token,values,int(stopped),0 if stopped else skill_tag(policy))==0,'target refused')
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


@contextmanager
def remote_session(lib):
    lib.slot_wait_site_rise.argtypes=[]
    lib.slot_wait_site_rise.restype=ct.c_int
    lib.slot_wait_handback.argtypes=[]
    lib.slot_wait_handback.restype=ct.c_int
    lib.slot_remote_close.argtypes=[]
    lib.slot_remote_close.restype=None
    try:
        rc=lib.slot_wait_site_rise()
        if rc==353:
            raise StandbyEnded('finish_requested')
        require(rc==0,'site request refused (%d) %s'%(rc,HANDOFF_ERRORS.get(rc,'未知原因')))
        yield
    finally:
        lib.slot_remote_close()


def run_round(folder,host,lidar,*,trt_package,site_confirmed=False,allow_zero_once=False):
    """One fresh handoff per child of the attended loop supervisor."""
    require(site_confirmed is True and os.isatty(0) and os.environ.get('GO2W_LOOP_FINISH'),
            'confirmed attended loop only')
    bound_trt=checked_components(folder,trt_package=trt_package)
    with _resolve_shadow_lock().open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        lib=checked_slot(folder)
        with verified_models(bound_trt,backend='trt',require_orin_package=True) as nets:
            with remote_session(lib):
                # No map or target follows the operator from the computer to the site.
                with live(host,lidar,allow_zero_once=allow_zero_once,diagnostic=False,
                          remote_loop=True) as stream:
                    stream.wait()
                    target=goal_at(stream.rows[-1]['pose'],floor_offset(stream.rows),distance=REMOTE_GOAL_M)
                    print('FLAT_GOAL forward_m=',REMOTE_GOAL_M,'local_xyz_m=',target.tolist(),flush=True)
                    policy=Policy(
                        nets,
                        target,
                        cap=1.5,
                        startup_ramp_steps=50,
                        strict_envelope=True,
                        check_elevation=True,
                    )
                    enabled=gc.isenabled()
                    gc.disable()
                    try:
                        result=service(lib,policy,stream,parkour_mode=False)
                    finally:
                        if enabled:gc.enable()
                print('PARK_RESULT',result,flush=True)
                require(result['parking']=='observed_quiet' and result['decisions']>0,
                        'no confirmed policy stop, manual recovery only')
                rc=lib.slot_wait_handback()
                require(rc==0,'factory return not verified (%d) %s'%(rc,HANDOFF_ERRORS.get(rc,'未知原因')))
                result['factory_restored']=True
                return result
