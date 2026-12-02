"""Skill-balanced, train-only PCA; no simulator dependency."""
import json
from pathlib import Path
import numpy as np


def fit_pca(groups, standardize=True):
    """Each skill receives equal probability, irrespective of sample count."""
    if not groups or any(len(x) < 2 or not np.isfinite(x).all() for x in groups):
        raise ValueError('Need finite training data with >=2 samples per skill')
    mean = np.mean([x.mean(axis=0, dtype=np.float64) for x in groups], axis=0)
    second = np.mean([np.mean(np.square(x.astype(np.float64)), axis=0) for x in groups], axis=0)
    scale = np.maximum(np.sqrt(np.maximum(second-mean**2, 0)), 1e-3) if standardize else np.ones_like(mean)
    cov = sum(((x-mean)/scale).T @ ((x-mean)/scale)/len(x) for x in groups)/len(groups)
    eigenvalues, vectors = np.linalg.eigh(cov)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.maximum(eigenvalues[order], 0)
    return mean, scale, vectors[:, order], eigenvalues


def reconstruction_metrics(x, mean, scale, vectors, dims):
    y = (x.astype(np.float64)-mean)/scale
    result = {}
    for d in dims:
        residual = y - (y @ vectors[:, :d]) @ vectors[:, :d].T
        raw_error = residual*scale
        per_frame = np.sqrt(np.mean(residual**2, axis=1))
        result[str(d)] = dict(normalized_mse=float(np.mean(residual**2)),
            per_frame_nrmse_p50_p95_p99=np.quantile(per_frame, [.5, .95, .99]).tolist(),
            raw_action_rmse_by_dimension=np.sqrt(np.mean(raw_error**2, axis=0)).tolist(),
            leg_target_rmse_rad=float(np.sqrt(np.mean((raw_error[:, :12]*.25)**2))),
            wheel_target_rmse_rad_s=float(np.sqrt(np.mean((raw_error[:, 12:]*10.)**2))))
    return result


def analyze(root, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    datasets, manifests, coverage = {}, {}, {}
    for skill in ['gait', 'climb', 'jump']:
        directory = Path(root)/skill
        manifest = json.loads((directory/'manifest.json').read_text())
        if not manifest['complete']:
            raise ValueError(f'Incomplete dataset: {skill}')
        chunks = []
        for shard in manifest['shards']:
            with np.load(directory/shard['file']) as data:
                from go2w_nav.terrain_free_loco.datasets.collection import sha256
                if sha256(directory/shard['file']) != shard['sha256']:
                    raise ValueError('Shard checksum mismatch')
                chunks.append({k:data[k] for k in ('actions','split','phase','env_id','episode_id','command','reset_mode','motion_id') + (('terrain_level',) if skill == 'climb' else ())})
        data = {k:np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
        if len(data['actions']) != manifest['samples'] or not np.isfinite(data['actions']).all():
            raise ValueError('Invalid samples')
        # A whole environment stream must remain in exactly one split.
        for env in np.unique(data['env_id']):
            if len(np.unique(data['split'][data['env_id']==env])) != 1:
                raise ValueError('Split leakage')
        datasets[skill], manifests[skill] = data, manifest
        count = lambda x: {str(k):int(v) for k,v in zip(*np.unique(x, return_counts=True))}
        coverage[skill] = dict(samples=len(data['actions']), split_counts=count(data['split']),
            phase_counts=count(data['phase']), reset_mode_counts=count(data['reset_mode']),
            motion_counts=count(data['motion_id']), command_min=data['command'].min(0).tolist(),
            command_max=data['command'].max(0).tolist(), completed_episodes=manifest['completed_episodes'],
            terminated_episodes=manifest['terminated_episodes'])
        if skill == 'climb':
            coverage[skill]['terrain_level_counts'] = count(data['terrain_level'])
    interfaces = [m['action_interface'] for m in manifests.values()]
    if not all(i == interfaces[0] for i in interfaces):
        raise ValueError('Skills have different action interfaces; canonicalization required')
    # Verify the physical error units used below, rather than guessing them.
    i = interfaces[0]
    if [t['name'] for t in i] != ['joint_pos','joint_vel'] or [t['scale'] for t in i] != [.25,10.]:
        raise ValueError('Unexpected action scale/order')
    groups = {k:v['actions'][v['split']==0].astype(np.float64) for k,v in datasets.items()}
    result = dict(coverage=coverage, models={}, checkpoint_hashes={k:v['checkpoint_sha256'] for k,v in manifests.items()},
        notes=['PCA fits training streams only; validation/test streams are disjoint.',
               'Mixed PCA weights each skill equally; phase frequencies are NOT balanced in this initial diagnostic.',
               'Includes failed and reference-initialized episodes, not a curated successful-action AE training set.',
               'Full 16-D PCA is an invertible coordinate transform, not evidence of useful compression.'])
    fig, axes = plt.subplots(1,2,figsize=(12,4.5))
    for standardize, ax in zip([True,False], axes):
        for name in ['gait','climb','jump','mixed']:
            selected = list(groups.values()) if name=='mixed' else [groups[name]]
            mean, scale, vectors, eigen = fit_pca(selected, standardize)
            ratio = eigen/max(eigen.sum(),1e-15)
            cumulative = np.cumsum(ratio)
            label = name+('_standardized' if standardize else '_raw')
            metrics = {}
            for skill, data in datasets.items():
                if name != 'mixed' and name != skill:
                    continue
                metrics[skill] = {split:reconstruction_metrics(data['actions'][data['split']==code],mean,scale,vectors,[4,8,12,16])
                                  for split,code in [('validation',1),('test',2)]}
            result['models'][label] = dict(explained_variance_ratio=ratio.tolist(), cumulative=cumulative.tolist(),
                dimensions_for_variance={str(t):min(16,int(np.searchsorted(cumulative,t)+1)) for t in [.9,.95,.99]},
                metrics=metrics)
            if name == 'mixed' and standardize:
                result['mixed_test_phase_metrics'] = {}
                for skill, data in datasets.items():
                    result['mixed_test_phase_metrics'][skill] = {str(int(phase)): reconstruction_metrics(
                        data['actions'][(data['split']==2) & (data['phase']==phase)], mean, scale, vectors, [4,8,12,16])
                        for phase in np.unique(data['phase'][data['split']==2])}
            np.savez(output/(label+'.npz'),mean=mean,scale=scale,components=vectors,eigenvalues=eigen)
            ax.plot(range(1,17), cumulative, marker='.',label=name)
        ax.set(title='Standardized actions' if standardize else 'Raw policy actions',xlabel='PCA dimensions',ylabel='Cumulative explained variance',ylim=(0,1.02))
        ax.grid(alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig(output/'explained_variance.png',dpi=160); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for skill in datasets:
        metrics = result['models']['mixed_standardized']['metrics'][skill]['test']
        dims = [4,8,12,16]
        axes[0].plot(dims, [metrics[str(d)]['leg_target_rmse_rad'] for d in dims], marker='o', label=skill)
        axes[1].plot(dims, [metrics[str(d)]['wheel_target_rmse_rad_s'] for d in dims], marker='o', label=skill)
    for ax, title, units in zip(axes, ['Leg targets', 'Wheel targets'], ['RMSE (rad)', 'RMSE (rad/s)']):
        ax.set(title=title, xlabel='PCA dimensions', ylabel=units)
        ax.grid(alpha=.3); ax.legend()
    fig.suptitle('Held-out reconstruction: shared standardized PCA')
    fig.tight_layout(); fig.savefig(output/'heldout_reconstruction.png', dpi=160); plt.close(fig)
    (output/'report.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    lines=['# Action PCA report','', '| Model | 90% | 95% | 99% |','|---|---:|---:|---:|']
    for name,model in result['models'].items():
        d=model['dimensions_for_variance']; lines.append(f'| {name} | {d["0.9"]} | {d["0.95"]} | {d["0.99"]} |')
    lines += ['', '## Collection coverage', '', '| Skill | Samples | Completed episodes | Terminated episodes |','|---|---:|---:|---:|']
    for skill,c in coverage.items():
        lines.append(f'| {skill} | {c["samples"]} | {c["completed_episodes"]} | {c["terminated_episodes"]} |')
    lines += ['', *result['notes']]
    (output/'report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:v['dimensions_for_variance'] for k,v in result['models'].items()},indent=2))
