"""Score pre-built contiguous latent windows [N,4,D], oldest to current.

The caller must exclude reset/gapped windows. Input NPZ must contain `windows`
and scalar `ae_sha256` matching the trained prior. Scores are not probabilities.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from go2w_nav.terrain_free_loco.latent_flow.conditional import load_conditional_flow


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cpu')
    a=p.parse_args();torch.set_num_threads(4)
    if a.output.exists():raise FileExistsError(a.output)
    model,artifact=load_conditional_flow(a.model,a.device)
    with np.load(a.input) as d:
        if str(d['ae_sha256'].item())!=artifact['config']['ae_sha256']:raise ValueError('AE mismatch')
        windows=d['windows']
    if windows.ndim!=3 or windows.shape[1:]!=(model.history_length+1,model.latent_dim):raise ValueError('Invalid window dimensions')
    calibration=artifact['calibration']
    with torch.inference_mode():
        score=torch.cat([model.score(b[:,-1],b[:,:-1]) for b in torch.as_tensor(windows,device=a.device,dtype=torch.float32).split(4096)]).cpu().numpy()
    excess=np.maximum(0,(score-calibration['threshold'])/calibration['scale'])
    a.output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(a.output,score=score,above_threshold=score>calibration['threshold'],penalty_unweighted=excess**2)
    print(json.dumps(dict(n=len(score),median=float(np.median(score)),above_threshold=float((excess>0).mean()))))

if __name__=='__main__':main()
