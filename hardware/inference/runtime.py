"""Isolated batch-one TensorRT network runner. No ROS, transport or actuator dependencies."""
import ctypes as ct
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

ABI = 'go2w-gait-climb-v3/10hz/67+3/12-3'
SKILLS = {'gait': '0ff5cf75f9be19ec9dac915614893b40274d3635aacbbe2deb6b7971f297b4e1',
          'climb': '2dda2b0773dd8e64aad4bddd47dadd2e948b4a1692d129c4848aba99b6ac833b'}
PLAN = ({'occ':[1,2,18,32,48], 'proprio':[1,67], 'goal':[1,3], 'scan_delta':[1,4]},
        {'logits':[1,2], 'gait_mean':[1,12], 'climb_mean':[1,3]})
LAYOUT = {'flat':PLAN, 'mixed':PLAN, 'gait':({'obs':[1,66]}, {'action':[1,16]}),
          'climb':({'obs':[1,53]}, {'action':[1,16]})}


def check(condition, context):
    if not condition:
        raise ValueError(context)


def verify(path, index, files):
    lines=(path/index).read_text().splitlines()
    check(len(lines)==len(files), index)
    for name in files:
        file=path/name
        check(file.is_file() and not file.is_symlink(), name)
        check(hashlib.sha256(file.read_bytes()).hexdigest()+'  '+name in lines, 'SHA-256 '+name)


def package(path):
    digest=hashlib.sha256((path/'package.sha256').read_bytes()+(path/'build.bash').read_bytes())
    check(path.name=='trt-'+digest.hexdigest()[:16],'package ID')
    verify(path,'package.sha256',['manifest.json']+[k+ext for k in LAYOUT for ext in ('.onnx','.npz')])
    verify(path,'engines.sha256',[k+'.engine' for k in LAYOUT])
    meta=json.loads((path/'manifest.json').read_text())
    check(meta['abi']==ABI and meta['batch']==1 and meta['dtype']=='float32' and
          meta['transport']=='none' and meta['input_source']=='synthetic','ABI mismatch')
    check(set(meta['models'])==set(LAYOUT),'model names')
    for name,(inputs,outputs) in LAYOUT.items():
        spec=meta['models'][name]
        check(spec['inputs']==list(inputs) and spec['outputs']==list(outputs)
              and spec['shapes']=={**inputs,**outputs},'shape mismatch '+name)
        if name in SKILLS:
            check(spec['sha256']==SKILLS[name], 'Skill digest '+name)
        else:
            check(spec['terrain']==('mixed16' if name=='mixed' else 'flat') and
                  spec['iteration']>0 and len(spec['config_sha256'])==64, 'Planner origin')
    return meta


def import_trt():
    # Expose only the NVIDIA binding, never the global Python site-packages tree.
    entry='/usr/lib/python3.8/dist-packages/tensorrt/__init__.py'
    spec=importlib.util.spec_from_file_location('tensorrt',entry)
    trt=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=trt
    spec.loader.exec_module(trt)
    check(trt.__version__=='8.5.2.2','TensorRT version changed, review and rebuild engines')
    return trt


class Cuda:
    def __init__(self):
        self.lib=ct.CDLL('/usr/local/cuda-11.4/lib64/libcudart.so.11.0')
        for name,types in {'cudaMalloc':[ct.POINTER(ct.c_void_p),ct.c_size_t],
                           'cudaFree':[ct.c_void_p],
                           'cudaMemcpy':[ct.c_void_p,ct.c_void_p,ct.c_size_t,ct.c_int],
                           'cudaGetDeviceCount':[ct.POINTER(ct.c_int)],
                           'cudaRuntimeGetVersion':[ct.POINTER(ct.c_int)]}.items():
            fn=getattr(self.lib,name)
            fn.argtypes=types
            fn.restype=ct.c_int
        n=ct.c_int()
        self.call('cudaGetDeviceCount',ct.byref(n))
        check(n.value>0,'CUDA device not found')
        self.call('cudaRuntimeGetVersion',ct.byref(n))
        check(n.value==11040,'CUDA runtime version changed')
        self.version=n.value

    def call(self,name,*args):
        code=getattr(self.lib,name)(*args)
        if code:
            raise RuntimeError('%s returned %d'%(name,code))

    def alloc(self,size):
        ptr=ct.c_void_p()
        self.call('cudaMalloc',ct.byref(ptr),size)
        return ptr.value


def validate_inputs(name, inputs):
    require=LAYOUT[name][0]
    check(set(inputs)==set(require),'input fields '+name)
    for key,shape in require.items():
        x=inputs[key]
        check(x.dtype==np.float32 and list(x.shape)==shape and x.flags.c_contiguous
              and np.isfinite(x).all(),key)
    if 'occ' in inputs:
        occ=inputs['occ']
        check(((occ==0)|(occ==1)).all() and (occ[:,0]<=occ[:,1]).all() and occ[:,1].any(),
              'invalid OCC')


class Network:
    """One synchronous context. Outputs are copied before the next call can reuse buffers."""
    def __init__(self,path,name,trt,runtime,cuda):
        self.name,self.cuda=name,cuda
        self.inputs,self.outputs=LAYOUT[name]
        self.engine=e=runtime.deserialize_cuda_engine((path/(name+'.engine')).read_bytes())
        check(e is not None and not e.has_implicit_batch_dimension, 'engine '+name)
        self.context=e.create_execution_context()
        check(self.context is not None,'context '+name)
        self.buffers={}
        self.ptrs=[]
        shapes={**self.inputs,**self.outputs}
        check(e.num_io_tensors==len(shapes) and e.num_optimization_profiles==1,'binding count')
        try:
            order=[None]*len(shapes)
            for i in range(e.num_io_tensors):
                key=e.get_tensor_name(i)
                check(key in shapes and key not in self.buffers and
                      (e.get_tensor_mode(key)==trt.TensorIOMode.INPUT)==(key in self.inputs) and
                      list(e.get_tensor_shape(key))==shapes[key] and
                      e.get_tensor_dtype(key)==trt.float32 and
                      e.get_tensor_format(key)==trt.TensorFormat.LINEAR, 'binding '+key)
                buf=np.empty(shapes[key],dtype=np.float32)
                ptr=cuda.alloc(buf.nbytes)
                self.buffers[key]=(ptr,buf)
                self.ptrs.append(ptr)
                order[e[key]]=ptr
            check(all(order),'incomplete binding order')
            self.ptrs=order
        except Exception:
            self.close()
            raise

    def infer(self,inputs):
        validate_inputs(self.name,inputs)
        for k in self.inputs:
            v=inputs[k]
            self.cuda.call('cudaMemcpy',self.buffers[k][0],v.ctypes.data,v.nbytes,1)
        check(self.context.execute_v2(self.ptrs),'execution failed')
        result={}
        for k in self.outputs:
            ptr,buf=self.buffers[k]
            self.cuda.call('cudaMemcpy',buf.ctypes.data,ptr,buf.nbytes,2)
            check(np.isfinite(buf).all(),'nonfinite '+k)
            result[k]=buf.copy()
        return result

    def close(self):
        self.context=None
        self.engine=None
        while self.ptrs:
            self.cuda.call('cudaFree',self.ptrs.pop())


def cases(path,name,spec):
    with np.load(path/(name+'.npz'),allow_pickle=False) as archive:
        check(set(archive.files)==set(spec['shapes']),'fixture keys')
        data={k:archive[k] for k in archive.files}
    for k,x in data.items():
        check(list(x.shape)==[spec['count']]+spec['shapes'][k] and
              x.dtype==np.float32 and np.isfinite(x).all(), 'fixture '+k)
    return [({k:np.ascontiguousarray(data[k][i]) for k in spec['inputs']},
             {k:data[k][i] for k in spec['outputs']}) for i in range(spec['count'])]


def compare(got,reference):
    check(set(got)==set(reference),'output heads')
    for key,y in reference.items():
        x=got[key]
        check(x.shape==y.shape and np.isfinite(x).all() and np.isfinite(y).all(),'output '+key)
        np.testing.assert_allclose(x,y,atol=1e-4,rtol=1e-4,err_msg=key)
        if key=='logits':
            check(x.argmax()==y.argmax(),'unmasked argmax changed')
    return max(float(np.max(abs(got[k]-y))) for k,y in reference.items())


def verify_engines(path):
    meta=package(path)
    trt=import_trt()
    cuda=Cuda()
    logger=trt.Logger(trt.Logger.WARNING)
    runtime=trt.Runtime(logger)
    nets={}
    report=dict(transport='none',source='synthetic',trt=trt.__version__,cuda=cuda.version,
                numpy=np.__version__,abi=meta['abi'],precision='FP32',networks={})
    try:
        for name in ('gait','climb','flat','mixed'):
            spec=meta['models'][name]
            nets[name]=net=Network(path,name,trt,runtime,cuda)
            vectors=cases(path,name,spec)
            err=max(compare(net.infer(x),y) for x,y in vectors)
            report['networks'][name]=dict(samples=len(vectors),max_abs=err,sha256=spec['sha256'])
    finally:
        for net in nets.values():
            net.close()
    return report


if __name__=='__main__':
    import os
    base=Path(os.environ['GO2W_INFERENCE_PACKAGE'])
    print('RESULT',json.dumps(verify_engines(base),allow_nan=False),flush=True)
