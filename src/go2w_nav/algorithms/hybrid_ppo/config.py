"""CLI types and fallback parameters for new runs."""

import math

DEFAULTS = {
    "horizon": 24,
    "lookahead": 0,
    "epochs": 4,
    "batch_size": 1024,
    "lr": 3.0e-4,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "target_kl": 0.05,
    "mode_entropy": 0.005,
    "skill_entropy": 0.0025,
    "command_entropy": 0.005,
    "skill_explore_eps": 0.02,
}


def apply_ppo(args, settings):
    """Use explicit CLI options first, then the run profile (or saved PPO settings)."""
    unknown = settings.keys() - DEFAULTS.keys()
    if unknown:
        raise ValueError(f"Unknown PPO options: {sorted(unknown)}")
    for name, default in DEFAULTS.items():
        value = getattr(args, name)
        if value is None:
            value = settings.get(name, default)
        types = (int,) if type(default) is int else (int, float)
        if type(value) not in types or not math.isfinite(value):
            raise ValueError(f"Invalid PPO option {name}")
        setattr(args, name, value)
    if min(args.horizon, args.epochs, args.batch_size, args.lr, args.target_kl) <= 0 or args.lookahead < 0:
        raise ValueError("Invalid PPO settings")
    if not 0 < args.gamma <= 1 or not 0 <= args.gae_lambda <= 1:
        raise ValueError("Invalid discount or lambda")
    if not 0.0 <= args.skill_explore_eps < 0.5:
        raise ValueError("Invalid skill_explore_eps")
