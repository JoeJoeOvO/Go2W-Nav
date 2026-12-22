"""Verify the pinned TensorRT bundle before supervised inference."""
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def verified_models():
    from inference import runtime as rt
    root=Path('/home/unitree/Go2W-Parkour/inference/trt-c9820579c0360052')
    models=rt.package(root)['models']
    trt=rt.import_trt()
    cuda=rt.Cuda()
    logger=trt.Logger(trt.Logger.WARNING)
    runtime=trt.Runtime(logger)
    nets={}
    try:
        for name in ('gait','climb','mixed'):
            net=nets[name]=rt.Network(root,name,trt,runtime,cuda)
            for x,y in rt.cases(root,name,models[name]):
                rt.compare(net.infer(x),y)
            print('verified',name,models[name]['sha256'][:16])
        yield nets
    finally:
        for net in nets.values():
            net.close()
