# Frozen SOTA action collection and PCA

The selected inputs are `outputs/sota_model/{gait,climb,jump}/model_005000.pt`.
The collector records deterministic policy means before action scaling. Actor and
critic are loaded strictly from each checkpoint; no optimization is performed.

## Layout

- `terrain_free_loco/datasets/collection.py`: collection and provenance.
- `terrain_free_loco/evaluation/pca.py`: CPU PCA and held-out reconstruction.
- `scripts/collect_skill_actions.py`, `scripts/analysis/analyze_action_pca.py`: entry points.
- `outputs/action_datasets/<run>/{smoke_v2,formal}/{skill}/`: sharded NPZ data,
  resolved environment configuration, model/shard SHA-256 hashes and episode table.
- `outputs/action_pca/<run>/`: numerical report, PCA transforms and plots.

## Sampling and interpretation

The collector uses training task configurations with observation corruption disabled.
Existing physics randomization and command distributions remain. Climb retains
36 height levels but uses two terrain columns, uniformly sampled initial levels,
and disables curriculum progression. Jump retains the training distribution of
reference-state initializations and ground starts; `reset_mode`, `motion_id` and
phase flags distinguish these. This is action-space coverage, NOT an expert success
benchmark. Terminated and incomplete trajectories are retained and identifiable. This first
collection stores only the combined termination flag: in Jump it includes success
and failure, so it cannot be interpreted as a failure label. Per-term termination
reasons should be added before outcome-based AE dataset curation.
No action noise, artificial inter-skill switching or AE training is introduced.

Each fixed environment stream is assigned to train/validation/test with a seeded
permutation (44/10/10 for 64 environments). No episode spans splits. PCA statistics
are fit only to training streams. The mixed model weights each skill equally.
Within-skill phase frequency is empirical, not balanced: later AE training should
consider phase weighting and failure filtering. A phase label 0 outside Jump means
unspecified, not a validated locomotion phase. Commands, body position, velocity
and joint state are retained for later stratification.

PCA is reported in raw policy coordinates and in standardized coordinates. Each
single-skill PCA uses that skill's training statistics; mixed PCA uses equal-skill
mixture statistics. Do not interpret raw/standardized curves as identical metrics.
Scales have a 1e-3 floor. Full 16-D reconstruction is a numerical consistency check,
not evidence of compression. The planned AE latent remains 16-D.

## Invocation

Run collection with the Isaac Lab Python, after launching the app through the script:

```bash
python scripts/collect_skill_actions.py --skill gait \
  --checkpoint outputs/sota_model/gait/model_005000.pt \
  --output outputs/action_datasets/NEW_RUN/formal/gait \
  --num-envs 64 --steps 4000 --seed 20261202 --headless --device cuda:0
python scripts/analysis/analyze_action_pca.py \
  --data outputs/action_datasets/NEW_RUN/formal \
  --output outputs/action_pca/NEW_RUN
```

Repeat for climb and jump. Outputs must not exist. On the current server, GPU
isolation also requires the single NVIDIA Vulkan ICD and the matching physical
renderer GPU index; see the archived launch script in the run directory. GPU 2
is excluded. The first failed startup log is preserved for traceability.

Validation: a CPU regression verifies mixture weighting, monotone reconstruction
error and exact full-rank reconstruction. All three 64-environment, 100-step
server smoke runs completed successfully and the smoke PCA validated matching
action interfaces, shard checksums and split isolation.

## 2026-12-02 run results

Run `20261202_sota_pca_v1` completed on server GPUs 0/1/3 (gait/climb/jump).
Each skill produced 256,000 frames (64 environments x 4,000 steps); total 768,000.
Each skill has 176,000 training, 40,000 validation and 40,000 test frames.
Sampled whole-GPU usage during collection was approximately 6.5--7.6 GB; these
are observations, not a continuously measured peak. All three exit codes were 0.

For standardized PCA, dimensions needed for 95% / 99% training variance:

| Dataset | 95% | 99% |
|---|---:|---:|
| Gait | 11 | 14 |
| Climb | 10 | 13 |
| Jump | 10 | 14 |
| Equal-skill mixture | 12 | 15 |

The mixed 8-D projection retains 85.85% of training variance; 12-D retains 96.36%.
On test streams, its 8-D leg-target RMSE is 0.090--0.112 rad, and wheel-target
RMSE is 3.35--4.40 rad/s. These are reconstruction errors, not measured closed-loop
performance degradation. Full 16-D PCA reconstructs to numerical precision.

Coverage: all 30 Jump reference IDs, 30 of 36 Climb levels, and Gait commands
spanning approximately the configured velocity/pose ranges. Jump is dominated by
rolling-only and post-touchdown frames; phase-balanced AE sampling remains needed.
No AE was trained; its planned latent size is still 16.

Local artifacts:
- `outputs/action_datasets/20261202_sota_pca_v1/`: full data, smoke/production logs,
  source manifest, launch script and local integrity checks.
- `outputs/action_pca/20261202_sota_pca_v1/`: report.json/report.md, eight fitted PCA
  transforms, explained-variance and held-out reconstruction plots.

No old artifacts were deleted. Initial failed Vulkan startup logs and server-side
sync backups are retained. No commit or push was performed.
