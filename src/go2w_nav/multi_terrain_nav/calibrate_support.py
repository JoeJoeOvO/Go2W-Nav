"""Build an AE-specific support bank using train streams; calibrate on validation only."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from .latent_support import LatentSupport
from go2w_nav.terrain_free_loco.autoencoder.model import load_autoencoder


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ae', type=Path, required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--bank-per-skill', type=int, default=10000)
    p.add_argument('--validation-per-skill', type=int, default=4000)
    p.add_argument('--k', type=int, default=10)
    p.add_argument('--quantile', type=float, default=.95)
    p.add_argument('--mode', choices=('global', 'per_skill'), default='global')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='cpu')
    args = p.parse_args()
    if not 0 < args.quantile < 1 or min(args.bank_per_skill, args.validation_per_skill, args.k) < 1:
        p.error('Invalid calibration sizes or quantile')
    if args.bank_per_skill < args.k:
        p.error('bank-per-skill must be >= k')
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    model, checkpoint = load_autoencoder(args.ae, args.device)
    rng = np.random.default_rng(args.seed)
    banks, vals, manifests = [], [], {}
    with torch.no_grad():
        for skill in ('gait', 'climb', 'jump'):
            root = args.data / skill
            meta = json.loads((root/'manifest.json').read_text())
            if meta['checkpoint_sha256'] != checkpoint['config']['checkpoint_hashes'][skill]:
                raise ValueError(f'Skill provenance mismatch: {skill}')
            if meta['action_interface'] != checkpoint['config']['action_interface']:
                raise ValueError(f'Action interface mismatch: {skill}')
            parts = {0: [], 1: []}
            env_ids = {0: set(), 1: set(), 2: set()}
            for file in sorted(root.glob('actions_*.npz')):
                with np.load(file) as data:
                    for split in (0, 1, 2):
                        mask = data['split'] == split
                        env_ids[split].update(data['env_id'][mask].tolist())
                        if split < 2:
                            parts[split].append(data['actions'][mask])
            if any(env_ids[i] & env_ids[j] for i, j in ((0,1),(0,2),(1,2))):
                raise ValueError('Environment-stream split leakage')
            for split, count, dest in ((0,args.bank_per_skill,banks),(1,args.validation_per_skill,vals)):
                actions = np.concatenate(parts[split])
                if len(actions) < count:
                    raise ValueError(f'Insufficient split {split} samples for {skill}')
                selected = actions[rng.choice(len(actions), count, replace=False)]
                dest.append(model.encode(torch.from_numpy(selected).to(args.device)).cpu())
            manifests[skill] = dict(manifest_sha256=hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest(),
                                   split_env_ids={str(k):sorted(v) for k,v in env_ids.items()})
        artifact = dict(format_version=1, bank=torch.cat(banks), labels=torch.arange(3).repeat_interleave(args.bank_per_skill),
            k=args.k, mode=args.mode, tau=[1.] if args.mode=='global' else [1.]*3,
            ae_sha256=hashlib.sha256(args.ae.read_bytes()).hexdigest(), seed=args.seed,
            distance='raw latent RMS Euclidean; no standardization', quantile=args.quantile,
            manifests=manifests, validation_per_skill=args.validation_per_skill)
        support = LatentSupport(artifact,args.device)
        distances = [support.distance(v.to(args.device), support.bank if args.mode=='global' else support.bank[support.labels==i]).cpu()
                     for i,v in enumerate(vals)]
        thresholds = [torch.quantile(torch.cat(distances),args.quantile)] if args.mode=='global' else [torch.quantile(d,args.quantile) for d in distances]
        artifact['tau'] = torch.stack(thresholds)
        support = LatentSupport(artifact,args.device)
        report = dict(ae_sha256=artifact['ae_sha256'],mode=args.mode,k=args.k,tau=artifact['tau'].tolist(),
            bank_size=len(artifact['bank']),validation_per_skill=args.validation_per_skill,
            per_skill_validation_ood={name:float((support.ratio(v.to(args.device))>1).float().mean())
                for name,v in zip(('gait','climb','jump'),vals)}, latent_std=artifact['bank'].std(0).tolist())
    torch.save(artifact,args.output/'support.pt')
    (args.output/'report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)


if __name__ == '__main__':
    main()
