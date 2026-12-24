"""Pinned offline interface for V3 (dual-skill) and V4 (4-skill gait3) deployment bundles."""
from dataclasses import dataclass, replace
import hashlib
import io
import json

import torch
from inference.runtime import ABI_V4 as RUNTIME_ABI_V4, SKILLS_V4
from go2w_nav.planner.config import TERRAINS, VERSION, PlannerConfig, Rewards
from go2w_nav.planner.networks.actor_critic import NavigationActorCritic
from go2w_nav.planner.skill_interface.contracts import CMD_DIMS, SKILL_NAMES
from go2w_nav.planner.skill_interface.gait3 import GAIT3_CMD_DIMS, GAIT3_HASHES, GAIT3_SKILL_NAMES
from go2w_nav.planner.skill_interface.loader import HASHES


@dataclass
class _V4Rewards(Rewards):
    # Only for reading archived deployment metadata. The training schema stays V3.
    power: float = 0.2
    leg_vel: float = 0.0
    angular_pitch: float = 0.005
    impact_threshold: float = 1.5
    leg_collision: float = 0.0


def _deployment_config(values, is_v4):
    if not is_v4:
        # Missing fields identify published pre-stop V3 checkpoints.
        course = dict(values["course"])
        course.setdefault("final_stop_speed", None)
        course.setdefault("strict_finish", False)
        return PlannerConfig.from_mapping(dict(values, course=course, gait_vx_max=values.get("gait_vx_max", 2.0)))
    # Keep the original checkpoint intact for its configuration digest.
    fields = dict(values)
    require(fields.pop("skill_set", None) == "gait3", "V4 skill set")
    for key in ("disable_jump", "disable_climb"):
        require(fields.pop(key, False) is False, key)
    course = dict(fields["course"])
    course.pop("explore_fraction", None)  # Training-only metadata in released checkpoints.
    fields["course"] = course
    rewards = _V4Rewards(**fields.pop("reward"))
    return replace(PlannerConfig.from_mapping(fields), reward=rewards)


def _validate_mixed_profiles(config, saved):
    n = len(TERRAINS)
    if config.num_envs < n or config.num_envs % n:
        raise ValueError(f"Mixed requires --num-envs divisible by {n}")
    if not saved.get("mixed16") or set(saved.get("terrain_configs", ())) != set(TERRAINS):
        raise ValueError("Incomplete Mixed checkpoint")
    shared = replace(config, num_envs=config.num_envs // n)
    for name in TERRAINS:
        profile = _deployment_config(saved["terrain_configs"][name], saved["version"] == ABI_V4)
        profile.validate()
        if profile != replace(shared, terrain=name, geometry=profile.geometry, reward=profile.reward):
            raise ValueError(f"Mixed common settings differ for {name}")
        if not profile.randomize_navigation or profile.course.goal_radii is None:
            raise ValueError("Mixed requires randomized navigation with per-level radii")

ABI = "go2w-gait-climb-v3/10hz/67+3/12-3"
PINNED = (
    "0ff5cf75f9be19ec9dac915614893b40274d3635aacbbe2deb6b7971f297b4e1",
    "2dda2b0773dd8e64aad4bddd47dadd2e948b4a1692d129c4848aba99b6ac833b",
)

ABI_V4 = "go2w-gait3-climb-v4/10hz/65+3/6-6-6-3"
PINNED_V4 = tuple(SKILLS_V4.values())
SKILL_NAMES_V4 = GAIT3_SKILL_NAMES
CMD_DIMS_V4 = GAIT3_CMD_DIMS

NAMES = [f"{leg}_{part}_joint" for part in ("hip", "thigh", "calf", "foot")
         for leg in ("FL", "FR", "RL", "RR")]
SDK_INDEX = [3, 0, 9, 6, 4, 1, 10, 7, 5, 2, 11, 8, 13, 12, 15, 14]
Q0 = torch.tensor([[0.] * 4 + [.8] * 4 + [-1.5] * 4 + [0.] * 4])
TIMING = dict(physics_dt=.005, skill_dt=.02, decision_dt=.1)
SETTINGS = dict(scan_delta=True, categorical_gait=False, legacy_skill_commands=False,
                rolling_hold=.4, climb_vx_max=1.5, pointcloud_dr=False,
                vision_delay_min_steps=-1, vision_delay_max_steps=-1)
SETTINGS_V4_COMMON = dict(scan_delta=True, categorical_gait=False, legacy_skill_commands=False,
                          rolling_hold=.4, climb_vx_max=1.5, skill_set="gait3")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def check_contract(abi="v3"):
    if abi == "v4" or abi == ABI_V4:
        require((RUNTIME_ABI_V4, GAIT3_HASHES, GAIT3_SKILL_NAMES, GAIT3_CMD_DIMS) ==
                (ABI_V4, PINNED_V4, ("rolling", "trot", "bound", "climb"), (6, 6, 6, 3)),
                "V4 repository contract changed")
        return
    require((VERSION, HASHES, SKILL_NAMES, CMD_DIMS) ==
            (ABI, PINNED, ("gait", "climb"), (12, 3)), "repository contract changed")


def validate(saved, *, abi=None):
    ver = saved.get("version")
    is_v4 = (abi in ("v4", ABI_V4)) if abi is not None else (ver == ABI_V4)
    if is_v4:
        check_contract("v4")
        require(ver == ABI_V4 and tuple(saved["skills"]) == PINNED_V4, "V4 version or skills")
        require(list(saved.get("enabled_skills", ())) == list(SKILL_NAMES_V4), "V4 skill order")
        require(all(saved.get(k) == v for k, v in TIMING.items()), "timing")
        cfg = saved["config"]
        for key, expected in SETTINGS_V4_COMMON.items():
            require(type(cfg.get(key)) is type(expected) and cfg[key] == expected, key)
        require(type(cfg.get("pointcloud_dr")) is bool, "pointcloud_dr")
    else:
        check_contract("v3")
        require(ver == ABI and tuple(saved["skills"]) == PINNED, "version or skills")
        require(saved.get("enabled_skills") == list(SKILL_NAMES), "skill order")
        require(all(saved.get(k) == v for k, v in TIMING.items()), "timing")
        cfg = saved["config"]
        for key, expected in SETTINGS.items():
            require(type(cfg.get(key)) is type(expected) and cfg[key] == expected, key)
    parsed = _deployment_config(cfg, is_v4)
    parsed.validate()
    if not is_v4:
        require(parsed.skill_set == "default" and not parsed.disable_climb and not parsed.disable_jump,
                "V3 requires both unmasked Gait and Climb")
    require(cfg.get("course", {}).get("navigation_version") in (2, 3), "navigation version")
    require(type(saved.get("mixed16", False)) is bool, "mixed flag")
    if saved.get("mixed16"):
        _validate_mixed_profiles(parsed, saved)
    else:
        require("terrain_configs" not in saved, "unexpected mixed profiles")
    require(type(saved["iteration"]) is int and saved["iteration"] >= 0, "iteration")
    return parsed


def load_planner(data, expected_hash, *, abi=None):
    """Only use project-generated, trusted checkpoints. Check digest before deserialization."""
    digest = hashlib.sha256(data).hexdigest()
    require(digest == expected_hash, "Planner SHA-256")
    saved = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    parsed = validate(saved, abi=abi)
    require(saved["iteration"] > 0, "test fixture")
    is_v4 = saved["version"] == ABI_V4
    model = NavigationActorCritic(4, skill_set=("gait3" if is_v4 else "default"))
    state = saved["model"]
    for name, ref in model.state_dict().items():
        x = state[name]
        require(x.shape == ref.shape and x.dtype == ref.dtype and x.isfinite().all(), name)
    model.load_state_dict(state, strict=True)
    config = {k: saved[k] for k in ("config", "terrain_configs", "ppo") if k in saved}
    config_bytes = json.dumps(config, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    info = dict(
        kind="provided",
        abi=saved["version"],
        iteration=saved["iteration"],
        terrain="mixed16" if saved.get("mixed16") else saved["config"]["terrain"],
        pointcloud_dr=bool(saved["config"].get("pointcloud_dr", False)),
        sha256=digest,
        config_sha256=hashlib.sha256(config_bytes).hexdigest(),
    )
    if not is_v4:
        info.update(gait_vx_max=float(parsed.gait_vx_max),
                    navigation_version=parsed.course.navigation_version,
                    final_stop_speed=parsed.course.final_stop_speed,
                    strict_finish=parsed.course.strict_finish,
                    hold_steps=parsed.course.hold_steps)
    return model.eval().requires_grad_(False), info
