# Shared action AE

Architecture: standardized 16-D action -> 128 ELU -> 64 ELU -> 16 tanh;
decoder: 16 -> 64 ELU -> 128 ELU -> 16 linear -> physical action scaling.
The public model consumes/returns original policy action units. Decoder has no
state, command, skill ID or phase input. No original skill weights are updated.

Training uses `20261202_sota_pca_v1/formal`, train streams only. A 3072-sample
batch contains 1024 samples per skill, sampled with replacement. Within each skill,
the empirical phase distribution is preserved. One epoch is 172 batches (528384
samples). Standardization is equal-skill mean/variance with std floor 1e-3.

Loss = standardized reconstruction MSE + 0.05 * local metric loss. Each batch uses
192 random anchors and their four nearest non-self action neighbors from the whole
batch, allowing cross-skill pairs. Distances are RMS Euclidean distances. Kappa is
the median latent/action local distance ratio at initialization on training data,
clamped to [0.02,0.5], then held fixed. Metric loss is (latent_distance/kappa -
action_distance)^2. No VAE or injected latent noise. Adam starts at 1e-3; validation
plateau for 8 epochs halves LR, with floor 1e-5. Gradient norm clipped at 10.

Three seeds 42/43/44 run 100 epochs independently. Each run saves the checkpoint
with minimum equal-skill validation MSE; the same criterion selects the candidate
for closed-loop evaluation. Tests do not select the model. Remaining seed variation
is reported rather than claiming three-seed downstream validation.

`train_ae.py` writes config, per-epoch metrics, best.pt and test_report.json.
`evaluate_ae.py` runs original and AE action chains as separate processes.
The two branches use matching seeds and initial conditions, and each gets its own
live observation thereafter. Evaluation uses new seeds, one initial episode per
environment. Initial root/joint states and commands are saved and compared. Gait
commands are held fixed during each episode. Observation noise is disabled while
training-task physical randomization is retained. Jump includes reference-state
recovery starts; report reset modes separately. It is not purely ground-start
jumping evaluation. Climb uses the same training platform geometry; its geometric
crossing proxy requires reaching x >= 3m relative to terrain spawn, staying within
the platform width during crossing, and upright posture when crossing. This proxy
is not a validated full climbing benchmark. Termination reasons (including Jump
success) are recorded before reset; combined termination does not mean failure.

Latent dimension 16 is not dimensional compression. Low reconstruction loss and
skill preservation alone do not establish a better planner action space.

No existing outputs are deleted. All artifacts reside in outputs/autoencoder/ and
outputs/ae_evaluation/. No commit/push is performed.

## Initial run: 20261202_ae16_metric_v1

Three training seeds each completed 100 epochs in 171--173 seconds, in parallel on
GPUs 0/1/3. Seed 44 epoch 97 was selected by balanced validation MSE 0.00016541.
Its test leg-target RMSE (gait/climb/jump) is 0.004418/0.002049/0.002653 rad;
wheel-target RMSE is 0.143367/0.067684/0.089931 rad/s. No |z|>0.98 saturation
was observed in the held-out test actions. A sampled held-out local-distance
correlation is 0.99657; only 0.75% of the sampled nearest-neighbor pairs cross
skill labels. Thus this diagnostic does not establish extensive cross-skill sharing.

Closed-loop evaluation took approximately 261 seconds, three skills in parallel,
three initial-condition seeds, 64 episodes per seed and branch (1152 total).
Every paired initial root state, joint position and command matched exactly.

| Metric | Original | With AE |
|---|---:|---:|
| Gait mean return | 40.4091 | 40.7828 |
| Gait vx RMSE (m/s) | 0.10895 | 0.10645 |
| Gait non-timeout terminations | 0/192 | 0/192 |
| Climb mean return | 48.1039 | 48.1356 |
| Climb geometric crossing proxy | 191/192 | 191/192 |
| Jump mean return | 224.8101 | 225.4581 |
| Jump task_succeeded terminations | 77/192 | 77/192 |

Jump includes rolling-only environments and reference-state initialization, so the
77/192 count is not a pure ground-start jump success rate. The Climb proxy is not
a formal terrain benchmark. These checks support approximate preservation under
this configuration, not statistical equivalence or downstream planner performance.
There was no model retraining or selection based on these closed-loop results.

The selected full AE checkpoint is
`outputs/autoencoder/20261202_ae16_metric_v1/seed44/best.pt`.
Training curves and complete reports are in the run's `summary/`; per-episode
closed-loop records, configs, initial snapshots and logs are in
`outputs/ae_evaluation/20261202_ae16_metric_v1/`.
All have been copied back locally; selected checkpoint and report SHA-256 match.

## 2026-12-03: updated SOTA with Unitree actuators

Recollected 256000 actions per skill (768000 total) from the updated SOTA models.
Collection validates both UnitreeActuatorCfg (delays 1..4) and runtime UnitreeActuator,
including synchronized delays. All data shards and checkpoint hashes were verified.
Data: `outputs/action_datasets/20261203_unitree_v1/formal/`.
Run: `outputs/autoencoder/20261203_unitree_ae16_v1/`.
Three seeds completed 100 epochs; seed44 epoch96 selected by balanced validation
MSE 0.0004234420. Held-out normalized RMSE: gait 0.0141381, climb 0.00829353,
jump 0.0232159 (relative to training action std, not action magnitude).
Unitree closed-loop evaluation: 192 episodes per skill and branch; matching initial
root states, joint positions and commands. Gait no base-contact/orientation failures
in either branch; Climb crossing proxy 192/192 in both; Jump task-success terminations
46/192 original vs 47/192 AE, with mixed initialization (not pure ground-start success).
Selected model copied to `outputs/sota_model/autoencoder/best.pt`; provenance is in
the adjacent `provenance.json`. Previous selected AE retained in this run as
`previous_selected_ae.pt`. No old datasets or results deleted.

## 2026-12-04 latent dimension ablation

Training now accepts `--latent-dim` (default 16). 8-D and 12-D were trained with three seeds and the existing Unitree dataset, 100 epochs each. Results and limitations: `outputs/autoencoder/20261204_latent_dims_v1/README.md`. Selected models: `outputs/sota_model/autoencoder_dim8/best.pt` and `outputs/sota_model/autoencoder_dim12/best.pt`. Existing 16-D model is unchanged. No new closed-loop or Planner evaluations performed.
