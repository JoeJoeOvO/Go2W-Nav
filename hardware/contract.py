"""Pinned offline interface. Asset names are not a verified hardware mapping."""
import hashlib
import io
import json
from dataclasses import asdict

import torch
from go2w_nav.algorithms.common import checkpoint
from go2w_nav.planner.config import VERSION, PlannerConfig, resolve_run
from go2w_nav.planner.networks.actor_critic import NavigationActorCritic
from go2w_nav.planner.skill_interface.contracts import CMD_DIMS, SKILL_NAMES
from go2w_nav.planner.skill_interface.loader import HASHES
from go2w_nav.tasks.mixed16 import profiles

ABI = "go2w-gait-climb-v3/10hz/67+3/12-3"
PINNED = (
    "0ff5cf75f9be19ec9dac915614893b40274d3635aacbbe2deb6b7971f297b4e1",
    "2dda2b0773dd8e64aad4bddd47dadd2e948b4a1692d129c4848aba99b6ac833b",
)
NAMES = [f"{leg}_{part}_joint" for part in ("hip", "thigh", "calf", "foot")
         for leg in ("FL", "FR", "RL", "RR")]
SDK_INDEX = [3, 0, 9, 6, 4, 1, 10, 7, 5, 2, 11, 8, 13, 12, 15, 14]
Q0 = torch.tensor([[0.] * 4 + [.8] * 4 + [-1.5] * 4 + [0.] * 4])
TIMING = dict(physics_dt=.005, skill_dt=.02, decision_dt=.1)
SETTINGS = dict(scan_delta=True, categorical_gait=False, legacy_skill_commands=False,
                rolling_hold=.4, climb_vx_max=1.5, pointcloud_dr=False,
                vision_delay_min_steps=-1, vision_delay_max_steps=-1)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def check_contract():
    require((VERSION, HASHES, SKILL_NAMES, CMD_DIMS) ==
            (ABI, PINNED, ("gait", "climb"), (12, 3)), "repository contract changed")


def validate(saved):
    check_contract()
    require(saved["version"] == ABI and saved["skills"] == PINNED, "version or skills")
    require(saved.get("enabled_skills") == list(SKILL_NAMES), "skill order")
    require(all(saved.get(k) == v for k, v in TIMING.items()), "timing")
    cfg = saved["config"]
    for key, expected in SETTINGS.items():
        require(type(cfg.get(key)) is type(expected) and cfg[key] == expected, key)
    parsed = PlannerConfig.from_mapping(cfg)
    parsed.validate()
    require(cfg.get("course", {}).get("navigation_version") == 2, "navigation version")
    require(type(saved.get("mixed16", False)) is bool, "mixed flag")
    if saved.get("mixed16"):
        profiles(parsed, saved)
    else:
        require("terrain_configs" not in saved, "unexpected mixed profiles")
    require(type(saved["iteration"]) is int and saved["iteration"] >= 0, "iteration")


def load_planner(data, expected_hash, *, test=False):
    """Only use project-generated, trusted checkpoints. Check digest before deserialization."""
    digest = hashlib.sha256(data).hexdigest()
    require(digest == expected_hash, "Planner SHA-256")
    # Use the project's training loader (no evaluation/Jump exception).
    saved = checkpoint.load(io.BytesIO(data), evaluation=False)
    validate(saved)
    require(test or saved["iteration"] > 0, "test fixture")
    model = NavigationActorCritic()
    state = saved["model"]
    for name, ref in model.state_dict().items():
        x = state[name]
        require(x.shape == ref.shape and x.dtype == ref.dtype and x.isfinite().all(), name)
    model.load_state_dict(state, strict=True)
    config = {k: saved[k] for k in ("config", "terrain_configs", "ppo") if k in saved}
    config_bytes = json.dumps(config, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    info = dict(kind="untrained-test" if test else "provided",
                iteration=saved["iteration"], terrain="mixed16" if saved.get("mixed16") else saved["config"]["terrain"],
                sha256=digest, config_sha256=hashlib.sha256(config_bytes).hexdigest())
    return model.eval().requires_grad_(False), info


def test_package(seed, mixed=False):
    """Untrained, in-memory test fixture. No file is created."""
    cfg, ppo = resolve_run("flat", None, None)
    parsed = PlannerConfig.from_mapping(cfg)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = NavigationActorCritic()
    saved = dict(version=ABI, skills=PINNED, enabled_skills=list(SKILL_NAMES),
                 config=asdict(parsed), ppo=ppo, iteration=0, model=model.state_dict(), **TIMING)
    if mixed:
        saved.update(mixed16=True, terrain_configs={k: asdict(v) for k, v in profiles(parsed).items()})
    return saved


def packed(saved):
    buf = io.BytesIO()
    torch.save(saved, buf)
    data = buf.getvalue()
    return data, hashlib.sha256(data).hexdigest()
