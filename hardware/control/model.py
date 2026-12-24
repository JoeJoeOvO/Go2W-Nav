"""Verify the pinned TensorRT or ONNX deployment bundle before supervised inference."""
from contextlib import contextmanager
import os
from pathlib import Path
import re

ORIN_INFERENCE_BASE = Path('/home/unitree/Go2W-Parkour/inference')
DEFAULT_ORIN_PACKAGE_V4 = ORIN_INFERENCE_BASE / 'trt-498f8165633b76d4'
DEFAULT_ORIN_PACKAGE_V3 = ORIN_INFERENCE_BASE / 'trt-c9820579c0360052'
DEFAULT_ORIN_PACKAGE = DEFAULT_ORIN_PACKAGE_V3
_TRT_PKG_RE = re.compile(r'^trt-[0-9a-f]{16}$')


@contextmanager
def verified_models(
    root=None,
    *,
    backend='auto',
    planner_name=None,
    require_orin_package=False,
):
    from inference import runtime as rt

    if require_orin_package:
        if backend != 'trt':
            raise ValueError('motor-capable hardware entry requires backend="trt"')
        target = DEFAULT_ORIN_PACKAGE if root is None else Path(root)
        if (
            not target.is_absolute()
            or target.is_symlink()
            or target.resolve() != target
            or target.parent != ORIN_INFERENCE_BASE
            or not _TRT_PKG_RE.fullmatch(target.name)
            or not target.is_dir()
            or target.stat().st_uid != os.geteuid()
        ):
            raise ValueError('unapproved Orin TensorRT package path')
        root = target
    else:
        if root is None:
            env_pkg = os.environ.get('GO2W_INFERENCE_PACKAGE')
            root = Path(env_pkg) if env_pkg else DEFAULT_ORIN_PACKAGE
        root = Path(root)

    if backend not in ('auto', 'trt', 'onnx'):
        raise ValueError(f'unsupported inference backend: {backend}')

    use_trt = (
        backend == 'trt'
        or (backend == 'auto' and (root / 'engines.sha256').is_file())
    )
    meta = rt.package(root) if use_trt else rt.verify_export_bundle(root)
    layout, skills, _ = rt.layout_for_bundle(meta)
    planner_name = rt.resolve_planner(meta, planner_name)
    models = meta['models']
    spec = models[planner_name]
    binding = dict(__abi__=meta['abi'], __planner__=planner_name,
                   __gait_vx_max__=spec.get('gait_vx_max', 2.0),
                   __navigation_version__=spec.get('navigation_version', 2))
    required = (*skills.keys(), planner_name)
    if use_trt:
        trt = rt.import_trt()
        cuda = rt.Cuda()
        logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)
        nets = {}
        try:
            for name in required:
                net = nets[name] = rt.Network(root, name, trt, runtime, cuda, layout=layout)
                vectors = rt.cases(root, name, models[name])
                rt.check(len(vectors) > 0, f'empty fixtures {name}')
                for x, y in vectors:
                    rt.compare(net.infer(x), y)
                print('verified', name, models[name]['sha256'][:16])
            nets.update(binding)
            yield nets
        finally:
            for net in nets.values():
                if hasattr(net, 'close'):
                    net.close()
    else:
        nets, loaded = rt.load_onnx_package(root, model_names=required, verify_fixtures=True)
        rt.check(loaded == meta, 'bundle changed during load')
        try:
            nets.update(binding)
            yield nets
        finally:
            for net in nets.values():
                if hasattr(net, 'close'):
                    net.close()
