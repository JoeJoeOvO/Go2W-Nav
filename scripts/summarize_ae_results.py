"""Summarize AE training and matched-initial-condition closed-loop results."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('--training',type=Path,required=True);p.add_argument('--evaluation',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=False)
selection=json.loads((a.training/'selection.json').read_text());report={'selection':selection,'training':{},'closed_loop':{}}
fig,ax=plt.subplots(figsize=(7,4))
for seed in [42,43,44]:
 d=a.training/f'seed{seed}';metrics=[json.loads(l) for l in (d/'metrics.jsonl').read_text().splitlines()]
 report['training'][str(seed)]=json.loads((d/'test_report.json').read_text())
 ax.plot([m['epoch'] for m in metrics],[m['val_mean_mse'] for m in metrics],label=f'seed {seed}')
ax.set(xlabel='Epoch',ylabel='Balanced validation MSE',yscale='log',title='16-D action AE + local metric');ax.legend();ax.grid(alpha=.3);fig.tight_layout();fig.savefig(a.output/'training.png',dpi=160);plt.close(fig)
for skill in ['gait','climb','jump']:
 modes={'original':[],'ae':[]};pairs=[]
 for seed in [31415,31416,31417]:
  dirs={mode:a.evaluation/f'{skill}_{seed}_{mode}' for mode in modes}
  initial={mode:np.load(d/'initial.npz') for mode,d in dirs.items()}
  for key in initial['original'].files:np.testing.assert_array_equal(initial['original'][key],initial['ae'][key])
  rows={mode:sorted(json.loads((d/'results.json').read_text())['episodes'],key=lambda e:e['env_id']) for mode,d in dirs.items()}
  for mode in modes:modes[mode]+=rows[mode]
  pairs += [y['return']-x['return'] for x,y in zip(rows['original'],rows['ae'])]
 def summarize(rows):
  total=sum(r['steps'] for r in rows)
  out={'episodes':len(rows),'mean_return':float(np.mean([r['return'] for r in rows])),
       'mean_length':float(np.mean([r['steps'] for r in rows])),
       'termination_counts':{k:sum(r['termination_terms'][k] for r in rows) for k in rows[0]['termination_terms']},
       'mean_abs_mechanical_power':sum(r['power'] for r in rows)/total,
       'leg_reconstruction_rmse_rad':(sum(r['leg_error_sq'] for r in rows)/total)**.5,
       'wheel_reconstruction_rmse_rad_s':(sum(r['wheel_error_sq'] for r in rows)/total)**.5}
  if skill=='gait':
   out['tracking_rmse']={k.removesuffix('_error_sq'):(sum(r[k] for r in rows)/total)**.5 for k in ['vx_error_sq','yaw_error_sq','height_error_sq','roll_error_sq','pitch_error_sq']}
  if skill=='climb':out['platform_crossing_proxy_rate']=float(np.mean([r['platform_crossed_proxy'] and not r['terminated'] for r in rows]))
  if skill=='jump':
   out['reset_mode_groups']={str(int(mode)):{'episodes':len(group),'task_succeeded_rate':float(np.mean([r['termination_terms']['task_succeeded'] for r in group])),
      'touchdown_rate':float(np.mean([r['touchdown_seen'] for r in group])),
      'mean_landing_error_when_observed':float(np.mean([r['touchdown_error'] for r in group if r['touchdown_error'] is not None])) if any(r['touchdown_error'] is not None for r in group) else None}
       for mode in sorted(set(r['reset_mode'] for r in rows)) for group in [[r for r in rows if r['reset_mode']==mode]]}
  return out
 report['closed_loop'][skill]={mode:summarize(rows) for mode,rows in modes.items()}
 report['closed_loop'][skill]['paired_return_delta_mean']=float(np.mean(pairs))
report['notes']=['Initial root states, joint positions and commands match exactly across paired branches.',
 '192 initial episodes per skill and branch, across three evaluation seeds; not a statistical equivalence certification.',
 'Climb crossing is a geometric proxy. Jump includes reference recovery starts.',
 'Same latent size as actions; no dimensional compression claim. Planner not trained.']
(a.output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
print(json.dumps(report['closed_loop'],indent=2))
