"""Fit centers on train bank, calibrate on validation envs, audit on separate validation envs."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import torch
from sklearn.cluster import KMeans
from .latent_support import LatentSupport
from .cluster_support import ClusterSupport
from go2w_nav.terrain_free_loco.autoencoder.model import load_autoencoder


def main():
    p=argparse.ArgumentParser()
    for key in ('ae','data','reference','output'):
        p.add_argument('--'+key,type=Path,required=True)
    args=p.parse_args(); args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4)
    rng=np.random.default_rng(42)
    ref=torch.load(args.reference,map_location='cpu',weights_only=False)
    assert hashlib.sha256(args.ae.read_bytes()).hexdigest()==ref['ae_sha256']
    model,meta=load_autoencoder(args.ae,'cpu')
    centers=[]; radii=[]; audits=[]; provenance={}; sparse=[]
    for i,skill in enumerate(('gait','climb','jump')):
        root=args.data/skill
        assert hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest()==ref['manifests'][skill]['manifest_sha256']
        actions=[]; ids=[]
        for file in sorted(root.glob('actions_*.npz')):
            with np.load(file) as a:
                m=a['split']==1; actions.append(a['actions'][m]);ids.append(a['env_id'][m])
        actions=np.concatenate(actions);ids=np.concatenate(ids)
        envs=np.unique(ids); assert len(envs)>=2
        fit_envs=envs[::2];audit_envs=envs[1::2]
        assert not set(envs)&set(ref['manifests'][skill]['split_env_ids']['0'])
        zs=[]
        for group in (fit_envs,audit_envs):
            indices=np.flatnonzero(np.isin(ids,group)); selected=rng.choice(indices,min(4000,len(indices)),replace=False)
            with torch.no_grad(): zs.append(model.encode(torch.from_numpy(actions[selected])).detach())
        bank=ref['bank'][ref['labels']==i]
        km=KMeans(n_clusters=64,random_state=42,n_init=10).fit(bank.numpy())
        c=torch.from_numpy(km.cluster_centers_).float()
        d=torch.cdist(zs[0],c); nearest=d.argmin(-1); best=d.min(-1).values
        shared=torch.quantile(best,.95); rs=[]; counts=[]
        for j in range(64):
            local=best[nearest==j]; counts.append(len(local))
            # Sparse regions fall back to the skill's shared validation radius.
            rs.append(torch.quantile(local,.95) if len(local)>=20 else shared)
        centers.append(c);radii.append(torch.stack(rs).clamp_min(1e-6));audits.append(zs[1]);sparse.append(sum(n<20 for n in counts))
        provenance[skill]=dict(calibration_env_ids=fit_envs.tolist(),audit_env_ids=audit_envs.tolist(),counts=counts)
    artifact=dict(method='cluster_balls',format_version=1,bank=torch.cat(centers),tau=torch.cat(radii),ae_sha256=ref['ae_sha256'],seed=42,clusters_per_skill=64,quantile=.95,provenance=provenance,reference_sha256=hashlib.sha256(args.reference.read_bytes()).hexdigest(),distance='raw Euclidean')
    cluster=ClusterSupport(artifact);knn=LatentSupport(ref)
    generator=torch.Generator().manual_seed(42)
    all_z=torch.cat(audits); subset=all_z[torch.randperm(len(all_z),generator=generator)[:1500]]
    probes={'skill_audit':all_z, 'perturbed':(subset+.1*torch.randn(subset.shape,generator=generator)).clamp(-1,1), 'interpolated':.5*(subset+subset.flip(0))}
    report=dict(sparse_radius_fallbacks=sparse,centers=192,radius_range=[float(artifact['tau'].min()),float(artifact['tau'].max())],probes={})
    with torch.no_grad():
        for name,z in probes.items():
            a=cluster.ratio(z)>1;b=knn.ratio(z)>1
            report['probes'][name]=dict(n=len(z),cluster_ood=float(a.float().mean()),knn_ood=float(b.float().mean()),agreement=float((a==b).float().mean()),cluster_accept_knn_reject=float((~a&b).float().mean()))
    torch.save(artifact,args.output/'support.pt');(args.output/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))

if __name__=='__main__':main()
