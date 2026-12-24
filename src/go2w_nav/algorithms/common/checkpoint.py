"""Training state including Adam, curriculum, random generators and policy format."""

import os

import torch

from go2w_nav.planner.config import ARCHIVE_VERSION, GAIT3_VERSION, VERSION
from go2w_nav.planner.skill_interface.contracts import ARCHIVE_SKILL_NAMES, SKILL_NAMES
from go2w_nav.planner.skill_interface.gait3 import GAIT3_HASHES, GAIT3_SKILL_NAMES
from go2w_nav.planner.skill_interface.loader import ARCHIVE_HASHES, HASHES


def load(path, *, evaluation=False):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    ver = saved.get("version")
    skills = tuple(saved.get("skills", ()))
    if ver == ARCHIVE_VERSION:
        if not evaluation:
            raise ValueError("Three-skill checkpoints are for evaluation and replay only. Start a new dual-skill run.")
        if skills != ARCHIVE_HASHES:
            raise ValueError("Archived frozen skill hashes differ")
        names = ARCHIVE_SKILL_NAMES
    elif ver == GAIT3_VERSION and skills == GAIT3_HASHES:
        if not evaluation:
            raise ValueError("V4 checkpoints are for evaluation and replay only. Train V3 Gait + Climb.")
        names = GAIT3_SKILL_NAMES
    elif ver == VERSION and skills == HASHES:
        names = SKILL_NAMES
    else:
        raise ValueError("Checkpoint version or frozen Skill hashes mismatch. Use the matching planner.")
    if tuple(saved.get("enabled_skills", names)) != names:
        raise ValueError("Checkpoint skill order mismatch")
    return saved


def restore(env, optimizer, args, saved):
    start, ticks = saved["iteration"], saved["ticks"]
    optimizer.load_state_dict(saved["optimizer"])
    for group in optimizer.param_groups:
        group["lr"] = args.lr
    for name, value in saved["curriculum"].items():
        getattr(env, name).copy_(value)
    torch.random.set_rng_state(saved["rng"])
    if saved["cuda_rng"] is not None:
        torch.cuda.set_rng_state(saved["cuda_rng"], env.device)
    env.reset(env.ids)
    return start, ticks


def save(env, model, optimizer, metadata, iteration, ticks, output):
    state = dict(
        **metadata,
        iteration=iteration,
        ticks=ticks,
        model=model.state_dict(),
        optimizer=optimizer.state_dict(),
        rng=torch.random.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state(env.device) if str(env.device).startswith("cuda") else None,
        curriculum={k: getattr(env, k).cpu() for k in ("level", "episodes", "wins")},
    )
    path = output / f"checkpoint_{iteration:06d}.pt"
    torch.save(state, path)
    tmp = output / ".last.pt"
    os.link(path, tmp)
    tmp.replace(output / "last.pt")
