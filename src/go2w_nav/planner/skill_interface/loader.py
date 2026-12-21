"""Frozen Go2W actors and 50 Hz execution adapted from OmniBot 3d878f3."""

import hashlib
import json
from pathlib import Path

import torch
from torch import nn

from .contracts import ARCHIVE_SKILL_NAMES, SKILL_NAMES
from .gait3 import GAIT3_ACTOR_OBS_DIMS, GAIT3_HASHES, GAIT3_SKILL_NAMES, GAIT3_STEPS

WEIGHTS = Path(__file__).resolve().parents[4] / "models/skills"
ARCHIVE_HASHES = (
    "0ff5cf75f9be19ec9dac915614893b40274d3635aacbbe2deb6b7971f297b4e1",
    "2dda2b0773dd8e64aad4bddd47dadd2e948b4a1692d129c4848aba99b6ac833b",
    "36bf6f3da6a42fd72cfd8ce09d95bf2f6125f99d2735b4f4914e857e0db2dd75",
)
HASHES = ARCHIVE_HASHES[: len(SKILL_NAMES)]


def skill_hashes(skill_set: str = "default", *, archive_jump: bool = False) -> tuple[str, ...]:
    if archive_jump:
        return ARCHIVE_HASHES
    return GAIT3_HASHES if skill_set == "gait3" else HASHES


def load_frozen_policy(index, device, root=WEIGHTS, *, skill_set="default"):
    is_gait3 = skill_set == "gait3"
    name = (GAIT3_SKILL_NAMES if is_gait3 else ARCHIVE_SKILL_NAMES)[index]
    path = Path(root) / name
    step = (GAIT3_STEPS if is_gait3 else (5000, 5000, 6000))[index]
    expected_hash = (GAIT3_HASHES if is_gait3 else ARCHIVE_HASHES)[index]
    in_dim = (GAIT3_ACTOR_OBS_DIMS if is_gait3 else (66, 53, 57))[index]
    meta = json.loads((path / "provenance.json").read_text())
    file = path / f"model_{step:06d}.pt"
    if hashlib.sha256(file.read_bytes()).hexdigest() != expected_hash or meta["sha256"] != expected_hash:
        raise ValueError(f"Skill checksum mismatch: {file}")
    state = torch.load(file, map_location="cpu", weights_only=False)
    if meta["task"] != state["task"] or state["task"] != f"Go2W-Nav-{name.title()}-v0" or state["updates"] != step:
        raise ValueError(f"Wrong frozen Skill: {file}")
    cfg = state["cfg"]["policy"]
    if cfg["activation"] != "elu" or cfg["actor_obs_normalization"] or cfg["actor_hidden_dims"] != [512, 256, 128]:
        raise ValueError("Incompatible Go2W actor or normalization")
    model = nn.Sequential(
        nn.Linear(in_dim, 512),
        nn.ELU(),
        nn.Linear(512, 256),
        nn.ELU(),
        nn.Linear(256, 128),
        nn.ELU(),
        nn.Linear(128, 16),
    )
    model.load_state_dict({k[6:]: v for k, v in state["model_state_dict"].items() if k.startswith("actor.")})
    return model.to(device).eval().requires_grad_(False)
