# Output organization

Results are grouped by training project, not execution host.

- `outputs/gait/`: current gait training, checkpoints, logs and launch records.
- `outputs/climb/`: Rough pretraining, initial climb training and continuation.
- `outputs/jump/`: current Jump training and launch records.
- `outputs/sota_model/{gait,climb,jump}/`: selected final models and provenance.
- The frozen motion prior uses `outputs/sota_model/autoencoder/` and `outputs/sota_model/conditional_flow/`. The `outputs/sota_model/planner/` directory is reserved for selected Planner checkpoints.
- Training runs use `outputs/autoencoder/`, `outputs/conditional_flow/` and `outputs/planner/`.

Old action datasets and trajectory-generation intermediates were deleted. Required Jump reference banks remain in source. Evaluation scripts/recipes are archived under `scripts/archive/evaluation/20261204/`; supply current model/data paths when re-running. Historical console logs retain their original paths.
