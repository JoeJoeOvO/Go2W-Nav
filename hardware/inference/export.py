"""Export the repository's V3 policy networks and synthetic test vectors on the workstation."""
from pathlib import Path
import argparse
import copy
import hashlib
import json
import subprocess
import sys

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
from export_inputs import collect_inputs, offline_skills
from contract import ABI, PINNED, load_planner, check_contract, require
from go2w_nav.planner.skill_interface.loader import load_frozen_policy

NAMES = ('occ','proprio','goal','scan_delta')


class Heads(nn.Module):
    def __init__(self, actor):
        super().__init__()
        self.actor = actor

    def forward(self, occ, proprio, goal, scan_delta):
        logits, means, _ = self.actor(dict(occ=occ, proprio=proprio, goal=goal, scan_delta=scan_delta))
        return logits, means[0], means[1]


class Groups(nn.Module):
    """Explicit FP32 reductions avoid a TensorRT InstanceNormalization plugin dependency."""
    def __init__(self, norm):
        super().__init__()
        self.groups = norm.num_groups
        self.eps = norm.eps
        self.register_buffer('scale', norm.weight.reshape(1,-1,1,1))
        self.register_buffer('bias', norm.bias.reshape(1,-1,1,1))

    def forward(self, x):
        v = x.reshape(1,self.groups,-1)
        diff = v-v.mean(2,keepdim=True)
        norm = diff / torch.sqrt((diff*diff).mean(2,keepdim=True)+self.eps)
        return norm.reshape_as(x)*self.scale+self.bias


def replace_groups(module):
    for name, child in module.named_children():
        if isinstance(child, nn.GroupNorm):
            setattr(module, name, Groups(child))
        else:
            replace_groups(child)


def synthetic_inputs():
    """Observe the existing offline executor. The two actors are driven by a fixed schedule."""
    values = {name: [] for name in ('gait','climb','planner')}
    skills = offline_skills()
    def save_actor(key):
        def save(module, inputs):
            values[key].append((inputs[0].detach().clone(),))
        return save
    for name, actor in zip(('gait','climb'), skills.models):
        actor.register_forward_pre_hook(save_actor(name))
    collect_inputs(skills, NAMES, values['planner'])
    # Include nonzero pose differences for the synthetic numerical comparison.
    for i, sample in enumerate(values["planner"]):
        values["planner"][i] = (*sample[:3], torch.tensor([.01*i,-.005*i,.001*i,.02*i])[None])
    return values


def export_one(folder, name, module, names, outputs, vectors):
    path = folder/(name+'.onnx')
    module.eval()
    target = copy.deepcopy(module)
    replace_groups(target)
    with torch.no_grad():
        torch.onnx.export(target, vectors[0], str(path), input_names=list(names),
                          output_names=list(outputs), opset_version=13, dynamo=False,
                          do_constant_folding=True)
    onnx.checker.check_model(str(path))
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=opts.inter_op_num_threads=1
    runtime=ort.InferenceSession(str(path),sess_options=opts,providers=['CPUExecutionProvider'])
    require([x.name for x in runtime.get_inputs()]==list(names),'ONNX inputs')
    require([x.name for x in runtime.get_outputs()]==list(outputs),'ONNX outputs')
    records={n:[] for n in (*names,*outputs)}
    err=0.
    for v in vectors:
        inp={k:t.numpy() for k,t in zip(names,v)}
        with torch.no_grad():
            y=module(*v)
        truth=y if isinstance(y,tuple) else (y,)
        result=runtime.run(None,inp)
        require(len(result)==len(truth),'ONNX heads')
        for k,ref,pred in zip(outputs,truth,result):
            a=ref.numpy()
            require(np.isfinite(a).all() and np.isfinite(pred).all(),'nonfinite output')
            np.testing.assert_allclose(pred,a,atol=1e-4,rtol=1e-4)
            err=max(err,float(abs(pred-a).max()))
            records[k].append(a)
        for k,a in inp.items():
            records[k].append(a)
    np.savez_compressed(folder/(name+'.npz'),**{k:np.stack(v) for k,v in records.items()})
    print(name, len(vectors),'PyTorch vs ONNX CPU max_abs',err,flush=True)
    return dict(inputs=list(names), outputs=list(outputs), count=len(vectors),
                shapes={k:list(v[0].shape) for k,v in records.items()}, cpu_max_abs=err)


def export(folder):
    check_contract()
    torch.set_num_threads(1)
    folder.mkdir(mode=0o700,exist_ok=False)
    v=synthetic_inputs()
    manifest=dict(abi=ABI,commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                  dtype='float32',batch=1,transport='none',input_source='synthetic',
                  versions=dict(torch=str(torch.__version__),onnx=onnx.__version__,ort=ort.__version__),models={})
    models=manifest['models']
    for i,name in enumerate(('gait','climb')):
        spec=export_one(folder,name,load_frozen_policy(i,'cpu'),('obs',),('action',),v[name])
        models[name]=dict(spec,sha256=PINNED[i])
    root=ROOT/'models/planner/v3'
    releases=json.loads((root/'manifest.json').read_text())['models']
    for name,rel in [('flat','single/flat/checkpoint_000500.pt'),('mixed','mixed16384/checkpoint_002000.pt')]:
        src=next(r for r in releases if r['path']==rel)
        actor,info=load_planner((root/rel).read_bytes(),src['sha256'])
        spec=export_one(folder,name,Heads(actor),NAMES,('logits','gait_mean','climb_mean'),v['planner'])
        models[name]=dict(spec,**info)
    (folder/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    files=sorted(folder.iterdir())
    (folder/'package.sha256').write_text(''.join(
        hashlib.sha256(f.read_bytes()).hexdigest()+'  '+f.name+'\n' for f in files))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('directory', type=Path)
    export(p.parse_args().directory)
