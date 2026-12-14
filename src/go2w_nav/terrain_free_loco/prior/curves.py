"""Training and validation-only exploration curves for multi-seed runs."""

import json
import numpy as np
from .exploration import exploration
from ..latent_flow import load_conditional_flow


def plot_run(run, out, chosen, *, data=None, latent=None, ae=None, draws=0):
    from matplotlib.figure import Figure

    conditional = latent is not None
    prefix = "free_seed" if conditional else "seed"
    logs = sorted(run.glob(prefix + "*/metrics.jsonl"))
    if not logs:
        raise ValueError(f"No training histories found in {run}")
    fig = Figure(figsize=(12, 7 if draws else 4), layout="constrained")
    axes = fig.subplots(2 if draws else 1, 2).flatten()
    for log in logs:
        rows = [json.loads(line) for line in log.read_text().splitlines()]
        epochs = [row["epoch"] for row in rows]
        seed = int(log.parent.name.removeprefix(prefix))
        label = f"seed {seed}"
        axes[0].plot(epochs, [row["train"] for row in rows], label=label)
        scores = [row["free_nll" if conditional else "balanced"] for row in rows]
        line = axes[1].plot(epochs, scores, label=label)[0]
        if seed == chosen["config"]["seed"] and chosen["epoch"] in epochs:
            axes[1].scatter(
                chosen["epoch"], scores[epochs.index(chosen["epoch"])], color=line.get_color(), s=60, zorder=3
            )
        if not draws:
            continue
        # Compare saved snapshots on identical validation histories. Never query the test set here.
        records = {}
        for path in [*sorted(log.parent.glob("epoch_*.pt")), log.parent / "best.pt", log.parent / "paired_best.pt"]:
            if not path.exists():
                continue
            flow, info = load_conditional_flow(path, latent.device)
            if any(info["config"][k] != chosen["config"][k] for k in ("ae_sha256", "data_sha256", "validation_design")):
                raise ValueError(f"Incompatible training snapshot: {path}")
            if info["epoch"] not in records:
                records[info["epoch"]] = exploration(data, latent, run, flow, ae, draws)
        with (out / f"{prefix}{seed}_exploration.jsonl").open("w") as f:
            for epoch in sorted(records):
                print(json.dumps(dict(epoch=epoch, **records[epoch]), allow_nan=False), file=f)
        for ax, key in zip(axes[2:], ["effective_ratio", "supported"]):
            ax.plot(sorted(records), [records[k].get(key, np.nan) for k in sorted(records)], marker=".", label=label)
    titles = [
        "Training NLL" if conditional else "Training loss",
        "Free-pair validation NLL" if conditional else "Balanced validation MSE",
        "Effective fraction of target cells",
        "Samples within target radius",
    ]
    for ax, title in zip(axes, titles):
        ax.set(title=title, xlabel="Epoch")
        ax.grid(alpha=0.2)
        ax.legend()
        if not conditional:
            ax.set_yscale("log")
    fig.savefig(out / "training.png", dpi=160)
