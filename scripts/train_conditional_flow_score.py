"""Offline conditional latent density training and scoring. No Planner mutation."""
import argparse, hashlib, json, math, sys, time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from go2w_nav.terrain_free_loco.autoencoder import load_autoencoder
from go2w_nav.terrain_free_loco.latent_flow.conditional import ConditionalLatentFlow, load_conditional_flow


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--ae', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--planner', type=Path, help='Optional temporal.npz, deterministic rollout')
    p.add_argument('--planner-checkpoint', type=Path)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--patience', type=int, default=15)
    p.add_argument('--device', default='cuda:0')
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4); torch.manual_seed(42); rng = np.random.default_rng(42)
    tick = time.monotonic(); skills = ['gait', 'climb', 'jump']
    ae, meta = load_autoencoder(a.ae, a.device); ae.requires_grad_(False)
    ae_hash = hashlib.sha256(a.ae.read_bytes()).hexdigest()
    data = {}; counts = {}; manifests = {}
    for skill in skills:
        folder = a.data / skill
        manifest = json.loads((folder / 'manifest.json').read_text())
        assert manifest['complete'] and manifest['checkpoint_sha256'] == meta['config']['checkpoint_hashes'][skill]
        manifests[skill] = hashlib.sha256((folder / 'manifest.json').read_bytes()).hexdigest()
        parts = {i: [] for i in range(3)}; gap_windows = 0; episode_splits = {}
        for shard in manifest['shards']:
            file = folder / shard['file']
            assert hashlib.sha256(file.read_bytes()).hexdigest() == shard['sha256']
            with np.load(file) as d:
                raw, steps, ep, split = (d[k] for k in ['actions', 'episode_step', 'episode_id', 'split'])
                for episode in np.unique(ep):
                    codes = np.unique(split[ep == episode]); assert len(codes) == 1
                    code = int(codes[0]); assert episode_splits.setdefault(int(episode), code) == code
                with torch.no_grad():
                    z = torch.cat([ae.encode(b) for b in torch.as_tensor(raw, device=a.device).split(8192)]).cpu().numpy()
                if not np.isfinite(z).all() or (abs(z) >= 1).any():
                    raise ValueError('Invalid/saturated skill latent')
                for i in range(3, len(z)):
                    sl = slice(i-3, i+1)
                    if len(set(ep[sl])) != 1 or not (np.diff(steps[sl]) == 1).all():
                        gap_windows += 1; continue
                    if not (split[sl] == split[i]).all():raise ValueError('Split leakage')
                    parts[int(split[i])].append(z[sl])
        data[skill] = {i: torch.as_tensor(np.stack(v), device=a.device) for i, v in parts.items()}
        counts[skill] = {str(i):len(v) for i,v in parts.items()} | {'rejected_windows':gap_windows}
    train = torch.cat([data[s][0] for s in skills])
    target = train[:,3]; history = train[:,:3].reshape(-1, ae.latent_dim)
    h = torch.atanh(target).double()
    arch = dict(history_length=3, layers=8, hidden=128)
    model = ConditionalLatentFlow(h.mean(0), h.std(0).clamp_min(1e-5), history.mean(0), history.std(0).clamp_min(1e-5), **arch).to(a.device)
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=5, factor=.5, min_lr=1e-5)
    cfg = dict(ae_sha256=ae_hash, ae_path=str(a.ae), data=str(a.data), manifests=manifests, counts=counts,
        history_length=3, control_dt=.02, seed=42, sampling='equal skills, with replacement', batch_size=2046,
        epochs=a.epochs, patience=a.patience, learning_rate=3e-4, training_only_statistics=True)
    (a.output/'config.json').write_text(json.dumps(cfg,indent=2))

    @torch.no_grad()
    def scores(windows):
        model.eval()
        return torch.cat([model.score(b[:,3], b[:,:3]) for b in windows.split(4096)]).cpu().numpy()

    best = float('inf'); stale = 0
    for epoch in range(1,a.epochs+1):
        model.train(); losses=[]
        for _ in range(math.ceil(len(train)/2046)):
            batch = torch.cat([data[s][0][torch.randint(len(data[s][0]),(682,),device=a.device)] for s in skills])
            loss = model.score(batch[:,3], batch[:,:3]).mean()
            if not torch.isfinite(loss):raise ValueError('Nonfinite training NLL')
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5); opt.step(); losses.append(loss.item())
        val={s:float(scores(data[s][1]).mean()) for s in skills}; metric=sum(val.values())/3; scheduler.step(metric)
        row=dict(epoch=epoch,train_nll_per_dim=float(np.mean(losses)),val_nll_per_dim=metric,per_skill=val,seconds=time.monotonic()-tick)
        with (a.output/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        if metric<best:
            best=metric;stale=0
            torch.save(dict(model=model.state_dict(),architecture=arch,latent_dim=ae.latent_dim,config=cfg,epoch=epoch),a.output/'best.pt')
        else:stale+=1
        print(json.dumps(row),flush=True)
        if stale>=a.patience:break
    model, artifact = load_conditional_flow(a.output/'best.pt',a.device)
    vals={s:scores(data[s][1]) for s in skills}
    n=min(map(len,vals.values()));balanced=np.concatenate([v[rng.choice(len(v),n,False)] for v in vals.values()])
    tau=float(np.quantile(balanced,.95));scale=max(float(np.quantile(balanced,.75)-np.quantile(balanced,.25)),.01)
    artifact['calibration']=dict(threshold=tau,scale=scale,method='balanced validation95%, IQR scale, NLL per dim')
    torch.save(artifact,a.output/'best.pt')
    report=dict(best_epoch=artifact['epoch'],seconds=time.monotonic()-tick,calibration=artifact['calibration'],skills={})
    def describe(v):return dict(n=len(v),median=float(np.median(v)),p95=float(np.quantile(v,.95)),above_threshold=float((v>tau).mean()))
    for skill in skills:
        test=data[skill][2];real=scores(test);rev=test.clone();rev[:,:3]=rev[:,:3].flip(1)
        # Preserve the immediate predecessor and current action; alter ONLY older history.
        altered=test.clone();shift=torch.as_tensor(rng.permutation(len(test)),device=a.device);altered[:,:2]=test[shift,:2]
        shuffled=test.clone();shuffled[:,:3]=test[shift,:3]
        rev_s=scores(rev);old_s=scores(altered);shuf_s=scores(shuffled)
        report['skills'][skill]={'real':describe(real),'reversed_history':describe(rev_s),'wrong_history':describe(shuf_s),
            'older_history_only':describe(old_s),'older_history_worse_fraction':float((old_s>real).mean()),
            'wrong_history_worse_fraction':float((shuf_s>real).mean())}
        with torch.no_grad():
            b=test[:256];w,_=model(b[:,3],b[:,:3]);err=(model.inverse(w,b[:,:3])-b[:,3]).abs().max().item()
        report['skills'][skill]['roundtrip_max_error']=err
        np.savez_compressed(a.output/f'{skill}_scores.npz',real=real,reversed=rev_s,wrong=shuf_s,older_only=old_s)
    if a.planner:
        if not a.planner_checkpoint:p.error('--planner-checkpoint is required for provenance')
        cp=torch.load(a.planner_checkpoint,map_location='cpu',weights_only=False)
        assert cp['ae_sha256']==ae_hash
        with np.load(a.planner) as d:
            z=d['z'];done=d['done'];actions=d['a'];windows=[];rates=[];provenance=[]
            for t in range(3,len(z)):
                for e in range(z.shape[1]):
                    if done[t-3:t,e].any():continue
                    window=z[t-3:t+1,e]
                    if (abs(window)>=1).any() or not np.isfinite(window).all():continue
                    windows.append(window);rates.append(np.sqrt(np.mean(((actions[t,e]-actions[t-1,e])/ae.scale.cpu().numpy())**2)));provenance.append((t,e))
        score=scores(torch.as_tensor(np.stack(windows),device=a.device));rate=np.array(rates)
        report['planner']=describe(score)|dict(iteration=cp['iteration'],rate_score_spearman=None,
            high_action_change=describe(score[rate>=np.quantile(rate,.95)]),other=describe(score[rate<np.quantile(rate,.95)]),
            protocol='deterministic 9 terrains level0, excluded reset-spanning windows; not causal validation')
        from scipy.stats import spearmanr
        report['planner']['rate_score_spearman']=float(spearmanr(score,rate).statistic)
        np.savez_compressed(a.output/'planner_scores.npz',score=score,action_rate=rate,step_env=provenance)
    (a.output/'report.json').write_text(json.dumps(report,indent=2));print('CONDITIONAL_FLOW_OK',json.dumps(report),flush=True)

if __name__=='__main__':main()
