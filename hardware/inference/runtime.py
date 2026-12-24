"""Isolated batch-one TensorRT and ONNXRuntime network runners (V3 dual-skill and V4 4-skill gait3)."""
import ctypes as ct
import hashlib
import importlib.util
import json
import re
from pathlib import Path
import sys

import numpy as np

ABI = 'go2w-gait-climb-v3/10hz/67+3/12-3'
SKILLS = {
    'gait': '0ff5cf75f9be19ec9dac915614893b40274d3635aacbbe2deb6b7971f297b4e1',
    'climb': '2dda2b0773dd8e64aad4bddd47dadd2e948b4a1692d129c4848aba99b6ac833b',
}
PLANNERS = {
    'flat': '5cb2b714a3dfe3a87f638fdd9d60cf76aac10503c820b65d1f2a7d10e837643e',
    'mixed': 'fcdfc4a783a9cdffe427ef2208063137fb6f7a6c68be4eb6c40125fa059b5e68',
}
PLAN = (
    {'occ': [1, 2, 18, 32, 48], 'proprio': [1, 67], 'goal': [1, 3], 'scan_delta': [1, 4]},
    {'logits': [1, 2], 'gait_mean': [1, 12], 'climb_mean': [1, 3]},
)
LAYOUT = {
    'flat': PLAN,
    'mixed': PLAN,
    'gait': ({'obs': [1, 66]}, {'action': [1, 16]}),
    'climb': ({'obs': [1, 53]}, {'action': [1, 16]}),
}

ABI_V4 = 'go2w-gait3-climb-v4/10hz/65+3/6-6-6-3'
SKILLS_V4 = {
    'rolling': '464eb04fa9f580d80954f88e78b1eefb816c74b2dd4e395412002373db4cb617',
    'trot': '52b9c8dedb1644c1ff0905d36815d480363f62fbc48c27161740b3307ce7a40c',
    'bound': '7355905cf86afe695ace7f5d2cbaf7247456ee5353223e620b19c5f38d849d95',
    'climb': '2dda2b0773dd8e64aad4bddd47dadd2e948b4a1692d129c4848aba99b6ac833b',
}
PLANNERS_V4 = {
    'mixed': 'a0f77e348cf335a7cc9b876909a6e76aba7fffad76d82ec435b883251b434cc8',
    'pcdr_mixed': '56becdc62461f0e7ff31889e6067cb7ba60a8ffcb055a8fd70741490e7193885',
}
PLAN_V4 = (
    {'occ': [1, 2, 18, 32, 48], 'proprio': [1, 65], 'goal': [1, 3], 'scan_delta': [1, 4]},
    {'logits': [1, 4], 'rolling_mean': [1, 6], 'trot_mean': [1, 6], 'bound_mean': [1, 6], 'climb_mean': [1, 3]},
)
LAYOUT_V4 = {
    'mixed': PLAN_V4,
    'pcdr_mixed': PLAN_V4,
    'rolling': ({'obs': [1, 56]}, {'action': [1, 16]}),
    'trot': ({'obs': [1, 58]}, {'action': [1, 16]}),
    'bound': ({'obs': [1, 58]}, {'action': [1, 16]}),
    'climb': ({'obs': [1, 53]}, {'action': [1, 16]}),
}


def check(condition, context):
    if not condition:
        raise ValueError(context)


def layout_for_abi(abi):
    if abi == ABI_V4:
        return LAYOUT_V4, SKILLS_V4, PLANNERS_V4
    if abi == ABI:
        return LAYOUT, SKILLS, PLANNERS
    raise ValueError(f'ABI mismatch: {abi}')


def layout_for_bundle(meta):
    # Custom exports have a distinct, complete three-network layout. Never
    # relax the pinned planner hashes of either published catalog.
    if 'selection' not in meta:
        return layout_for_abi(meta.get('abi'))
    check(meta.get('abi') == ABI, 'custom Planner ABI')
    pin = meta['selection']
    check(isinstance(pin, dict) and set(pin) == {'checkpoint_sha256', 'config_sha256'}
          and all(isinstance(d, str) and re.fullmatch('[0-9a-f]{64}', d) for d in pin.values()),
          'custom Planner identity')
    return dict(gait=LAYOUT['gait'], climb=LAYOUT['climb'], planner=PLAN), SKILLS, {'planner': pin['checkpoint_sha256']}


def resolve_planner(meta, name=None):
    _, _, planners = layout_for_bundle(meta)
    if name is None:
        name = 'planner' if 'selection' in meta else 'mixed'
    check(name in planners, f'unknown planner {name}')
    return name


def verify(path, index, files):
    check((path / index).is_file() and not (path / index).is_symlink(), index)
    lines = (path / index).read_text().splitlines()
    check(len(lines) == len(files), index)
    for name in files:
        file = path / name
        check(file.is_file() and not file.is_symlink(), name)
        check(hashlib.sha256(file.read_bytes()).hexdigest() + '  ' + name in lines, 'SHA-256 ' + name)


def verify_export_bundle(path):
    """Verify an exported ONNX + NPZ directory (workstation / Sim2Sim / pre-TRT stage)."""
    path = Path(path)
    check(path.is_dir() and not path.is_symlink(), 'bundle directory')
    manifest_file = path / 'manifest.json'
    check(manifest_file.is_file() and not manifest_file.is_symlink(), 'manifest.json')
    meta = json.loads(manifest_file.read_text())
    layout, skills, planners = layout_for_bundle(meta)
    check(meta['batch'] == 1 and meta['dtype'] == 'float32' and
          meta['transport'] == 'none' and meta['input_source'] == 'synthetic', 'manifest header')
    present = set(meta['models'])
    check(present == set(layout), 'model names')
    verify(path, 'package.sha256', ['manifest.json'] + [k + ext for k in sorted(present) for ext in ('.onnx', '.npz')])
    for name in sorted(present):
        inputs, outputs = layout[name]
        spec = meta['models'][name]
        cnt = spec.get('count')
        check(isinstance(cnt, int) and not isinstance(cnt, bool) and cnt > 0, 'fixture count ' + name)
        check(spec['inputs'] == list(inputs) and spec['outputs'] == list(outputs)
              and spec['shapes'] == {**inputs, **outputs}, 'shape mismatch ' + name)
        if name in skills:
            check(spec['sha256'] == skills[name], 'Skill digest ' + name)
        else:
            check(spec['sha256'] == planners[name], 'Planner digest ' + name)
            check(type(spec['iteration']) is int and spec['iteration'] > 0 and
                  re.fullmatch('[0-9a-f]{64}', spec['config_sha256']), 'Planner origin')
            if name == 'planner':
                check(spec['config_sha256'] == meta['selection']['config_sha256'] and
                      re.fullmatch('[a-z][a-z0-9_]*', spec['terrain']), 'custom Planner config')
                check(spec.get('gait_vx_max') in (1.5, 2.0) and
                      type(spec.get('navigation_version')) is int and spec['navigation_version'] in (2, 3),
                      'unsupported command or navigation contract')
            else:
                check(spec['terrain'] in ('mixed16', 'flat'), 'Planner terrain')
                if meta['abi'] == ABI:
                    check(spec.get('gait_vx_max', 2.0) == 2.0 and spec.get('navigation_version', 2) == 2,
                          'published V3 command or navigation contract')
            if meta['abi'] == ABI_V4:
                expected_pcdr = (name == 'pcdr_mixed')
                check(spec.get('pointcloud_dr') is expected_pcdr, 'Planner PCDR identity ' + name)
    return meta


def package(path):
    """Verify a built Orin TensorRT package (`trt-<16hex>`)."""
    digest = hashlib.sha256((path / 'package.sha256').read_bytes() + (path / 'build.bash').read_bytes())
    check(path.name == 'trt-' + digest.hexdigest()[:16], 'package ID')
    meta = verify_export_bundle(path)
    present = sorted(meta['models'])
    verify(path, 'engines.sha256', [k + '.engine' for k in present])
    return meta


def import_trt():
    entry = '/usr/lib/python3.8/dist-packages/tensorrt/__init__.py'
    spec = importlib.util.spec_from_file_location('tensorrt', entry)
    trt = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = trt
    spec.loader.exec_module(trt)
    check(trt.__version__ == '8.5.2.2', 'TensorRT version changed, review and rebuild engines')
    return trt


class Cuda:
    def __init__(self):
        self.lib = ct.CDLL('/usr/local/cuda-11.4/lib64/libcudart.so.11.0')
        for name, types in {'cudaMalloc': [ct.POINTER(ct.c_void_p), ct.c_size_t],
                            'cudaFree': [ct.c_void_p],
                            'cudaMemcpy': [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_int],
                            'cudaGetDeviceCount': [ct.POINTER(ct.c_int)],
                            'cudaRuntimeGetVersion': [ct.POINTER(ct.c_int)]}.items():
            fn = getattr(self.lib, name)
            fn.argtypes = types
            fn.restype = ct.c_int
        n = ct.c_int()
        self.call('cudaGetDeviceCount', ct.byref(n))
        check(n.value > 0, 'CUDA device not found')
        self.call('cudaRuntimeGetVersion', ct.byref(n))
        check(n.value == 11040, 'CUDA runtime version changed')
        self.version = n.value

    def call(self, name, *args):
        code = getattr(self.lib, name)(*args)
        if code:
            raise RuntimeError('%s returned %d' % (name, code))

    def alloc(self, size):
        ptr = ct.c_void_p()
        self.call('cudaMalloc', ct.byref(ptr), size)
        return ptr.value


def validate_inputs(name, inputs, *, layout=LAYOUT):
    require = layout[name][0]
    check(set(inputs) == set(require), 'input fields ' + name)
    for key, shape in require.items():
        x = inputs[key]
        check(x.dtype == np.float32 and list(x.shape) == shape and x.flags.c_contiguous
              and np.isfinite(x).all(), key)
    if 'occ' in inputs:
        occ = inputs['occ']
        check(((occ == 0) | (occ == 1)).all() and (occ[:, 0] <= occ[:, 1]).all() and occ[:, 1].any(),
              'invalid OCC')


class Network:
    """One synchronous TensorRT context. Outputs are copied before the next call can reuse buffers."""
    def __init__(self, path, name, trt, runtime, cuda, *, layout=LAYOUT):
        self.name, self.cuda, self.layout = name, cuda, layout
        self.inputs, self.outputs = layout[name]
        self.engine = e = runtime.deserialize_cuda_engine((path / (name + '.engine')).read_bytes())
        check(e is not None and not e.has_implicit_batch_dimension, 'engine ' + name)
        self.context = e.create_execution_context()
        check(self.context is not None, 'context ' + name)
        self.buffers = {}
        self.ptrs = []
        shapes = {**self.inputs, **self.outputs}
        check(e.num_io_tensors == len(shapes) and e.num_optimization_profiles == 1, 'binding count')
        try:
            order = [None] * len(shapes)
            for i in range(e.num_io_tensors):
                key = e.get_tensor_name(i)
                check(key in shapes and key not in self.buffers and
                      (e.get_tensor_mode(key) == trt.TensorIOMode.INPUT) == (key in self.inputs) and
                      list(e.get_tensor_shape(key)) == shapes[key] and
                      e.get_tensor_dtype(key) == trt.float32 and
                      e.get_tensor_format(key) == trt.TensorFormat.LINEAR, 'binding ' + key)
                buf = np.empty(shapes[key], dtype=np.float32)
                ptr = cuda.alloc(buf.nbytes)
                self.buffers[key] = (ptr, buf)
                self.ptrs.append(ptr)
                order[e[key]] = ptr
            check(all(order), 'incomplete binding order')
            self.ptrs = order
        except Exception:
            self.close()
            raise

    def infer(self, inputs):
        validate_inputs(self.name, inputs, layout=self.layout)
        for k in self.inputs:
            v = inputs[k]
            self.cuda.call('cudaMemcpy', self.buffers[k][0], v.ctypes.data, v.nbytes, 1)
        check(self.context.execute_v2(self.ptrs), 'execution failed')
        result = {}
        for k in self.outputs:
            ptr, buf = self.buffers[k]
            self.cuda.call('cudaMemcpy', buf.ctypes.data, ptr, buf.nbytes, 2)
            check(np.isfinite(buf).all(), 'nonfinite ' + k)
            result[k] = buf.copy()
        return result

    def close(self):
        self.context = None
        self.engine = None
        while self.ptrs:
            self.cuda.call('cudaFree', self.ptrs.pop())


class OnnxNetwork:
    """Batch-one ONNXRuntime runner enforcing the exact same input/output contract as TensorRT Network."""
    def __init__(self, path, name, *, layout=LAYOUT_V4):
        import onnxruntime as ort

        self.name = name
        self.layout = layout
        self.inputs, self.outputs = layout[name]
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(path / (name + '.onnx')),
            sess_options=opts,
            providers=['CPUExecutionProvider'],
        )
        check([x.name for x in self.session.get_inputs()] == list(self.inputs), 'ONNX input binding ' + name)
        check([x.name for x in self.session.get_outputs()] == list(self.outputs), 'ONNX output binding ' + name)
        self._out_names = list(self.outputs)

    def infer(self, inputs):
        validate_inputs(self.name, inputs, layout=self.layout)
        raw_outs = self.session.run(self._out_names, inputs)
        result = {}
        for k, arr in zip(self._out_names, raw_outs):
            out = np.ascontiguousarray(arr, dtype=np.float32)
            check(list(out.shape) == self.outputs[k] and np.isfinite(out).all(), 'nonfinite ' + k)
            result[k] = out
        return result

    def close(self):
        self.session = None


def cases(path, name, spec):
    cnt = spec.get('count')
    check(isinstance(cnt, int) and not isinstance(cnt, bool) and cnt > 0, 'fixture count ' + name)
    with np.load(path / (name + '.npz'), allow_pickle=False) as archive:
        check(set(archive.files) == set(spec['shapes']), 'fixture keys')
        data = {k: archive[k] for k in archive.files}
    for k, x in data.items():
        check(list(x.shape) == [cnt] + spec['shapes'][k] and
              x.dtype == np.float32 and np.isfinite(x).all(), 'fixture ' + k)
    return [({k: np.ascontiguousarray(data[k][i]) for k in spec['inputs']},
             {k: data[k][i] for k in spec['outputs']}) for i in range(cnt)]


def compare(got, reference):
    check(set(got) == set(reference), 'output heads')
    for key, y in reference.items():
        x = got[key]
        check(x.shape == y.shape and np.isfinite(x).all() and np.isfinite(y).all(), 'output ' + key)
        np.testing.assert_allclose(x, y, atol=1e-4, rtol=1e-4, err_msg=key)
        if key == 'logits':
            check(x.argmax() == y.argmax(), 'unmasked argmax changed')
    return max(float(np.max(abs(got[k] - y))) for k, y in reference.items())


def load_onnx_package(path, *, model_names=None, verify_fixtures=True):
    """Load and verify an exported ONNX bundle for Sim2Sim or workstation verification."""
    path = Path(path)
    meta = verify_export_bundle(path)
    layout, _, _ = layout_for_bundle(meta)
    selected = list(model_names) if model_names is not None else sorted(meta['models'])
    nets = {}
    try:
        for name in selected:
            spec = meta['models'][name]
            net = nets[name] = OnnxNetwork(path, name, layout=layout)
            if verify_fixtures:
                for x, y in cases(path, name, spec):
                    compare(net.infer(x), y)
        return nets, meta
    except Exception:
        for net in nets.values():
            net.close()
        raise


def verify_engines(path):
    meta = package(path)
    layout, _, _ = layout_for_bundle(meta)
    trt = import_trt()
    cuda = Cuda()
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    nets = {}
    report = dict(transport='none', source='synthetic', trt=trt.__version__, cuda=cuda.version,
                  numpy=np.__version__, abi=meta['abi'], precision='FP32', networks={})
    try:
        for name in sorted(meta['models']):
            spec = meta['models'][name]
            nets[name] = net = Network(path, name, trt, runtime, cuda, layout=layout)
            vectors = cases(path, name, spec)
            err = max(compare(net.infer(x), y) for x, y in vectors)
            report['networks'][name] = dict(samples=len(vectors), max_abs=err, sha256=spec['sha256'])
    finally:
        for net in nets.values():
            net.close()
    return report


if __name__ == '__main__':
    import os
    base = Path(os.environ['GO2W_INFERENCE_PACKAGE'])
    print('RESULT', json.dumps(verify_engines(base), allow_nan=False), flush=True)
