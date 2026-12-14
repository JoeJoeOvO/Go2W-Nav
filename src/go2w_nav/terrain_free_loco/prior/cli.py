"""Command line interfaces for offline training and evaluation."""

import argparse
from pathlib import Path
import torch
from .training import train


def setup(device):
    torch.set_num_threads(4)
    if device.type == "cuda":
        torch.cuda.set_device(device.index if device.index is not None else 0)


def train_main(conditional=False):
    p = argparse.ArgumentParser(
        description="Train freely paired conditional flow" if conditional else "Train region-balanced action AE"
    )
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", type=torch.device, default="cuda:0")
    p.add_argument("--batch-size", type=int, default=3072, help="Number of train Voronoi cells")
    p.add_argument("--epochs", type=int, default=300 if conditional else 500)
    p.add_argument("--patience", type=int, default=30 if conditional else 50)
    p.add_argument("--lr", type=float, default=0.0003 if conditional else 0.001)
    p.add_argument("--seeds", "--seed", type=int, default=[42, 43, 44], nargs="+")
    if conditional:
        p.add_argument("--ae", type=Path, required=True)
    else:
        p.set_defaults(ae=None)
        p.add_argument("--workers", type=int, default=-1, help="CPU workers for exact nearest neighbors")
        p.add_argument("--metric-weight", type=float, default=0.05)
        p.add_argument("--latent-dim", type=int, default=16)
        p.add_argument("--resume", type=Path, help="Warm-start weights and metric scale on the same data")
    a = p.parse_args()
    if min(a.batch_size, a.epochs, a.patience, a.lr) <= 0 or len(set(a.seeds)) != len(a.seeds):
        p.error("Expected positive hyperparameters and unique seeds")
    if not conditional and (a.metric_weight < 0 or a.latent_dim < 1 or a.workers == 0 or a.workers < -1):
        p.error("Invalid AE hyperparameters")
    setup(a.device)
    a.data = a.data.resolve()
    if conditional:
        a.ae = a.ae.resolve()
    train(a)


def evaluate_main(conditional=False):
    from .evaluation import evaluate_ae, evaluate_flow

    p = argparse.ArgumentParser(
        description=(
            "Evaluate the conditional prior"
            if conditional
            else "Evaluate offline reconstruction. Use --mode original or --mode ae for Isaac Lab rollouts."
        )
    )
    p.add_argument("--device", type=torch.device, default="cuda:0")
    for arg in ("--output", "--data", "--ae"):
        p.add_argument(arg, type=Path, required=not conditional)
    p.add_argument("--run", type=Path, required=conditional)
    p.add_argument(
        "--curves",
        action="store_true",
        help="Plot training histories and compare saved conditional snapshots on validation histories",
    )
    if conditional:
        p.add_argument("--checkpoint", type=Path, help="Defaults to RUN/best.pt")
        p.add_argument(
            "--draws",
            type=int,
            default=1024,
            help="Gaussian draws per fixed validation history, 0 disables exploration",
        )
    else:
        p.add_argument("--mode", choices=["offline"], required=True)
    args = p.parse_args()
    setup(args.device)
    if conditional:
        if args.draws < 0:
            p.error("Expected nonnegative --draws")
        args.output = args.output or args.run / "evaluation"
        evaluate_flow(args)
    else:
        evaluate_ae(args)
