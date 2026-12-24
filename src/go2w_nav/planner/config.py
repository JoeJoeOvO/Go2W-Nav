"""Single-terrain training and evaluation contracts."""

import json
import math
import warnings
from copy import deepcopy
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml

CONFIG_ROOT = Path(__file__).resolve().parents[3] / "configs/planner"
PROFILE_NAMES = {
    "pyramid_stairs_inv": "stairs_up",
    "pyramid_stairs": "stairs_down",
    "hf_pyramid_slope_inv": "slope_up",
    "hf_pyramid_slope": "slope_down",
}

NINE_FAMILIES = (
    "pyramid_stairs",
    "pyramid_stairs_inv",
    "boxes",
    "random_rough",
    "hf_pyramid_slope",
    "hf_pyramid_slope_inv",
    "gap",
    "low_pass",
    "high_platform",
)
NEW_FAMILIES = ("bar", "slanted_landing", "stepping_stones", "boulder", "double_bridge", "obstacle_field")
TERRAINS = (*NINE_FAMILIES, "flat", *NEW_FAMILIES)
SPLITS = {"train": 0, "validation": 1, "test": 2}
VERSION = "go2w-gait-climb-v3/10hz/67+3/12-3"
ARCHIVE_VERSION = "go2w-skill-v3/10hz/67+3/12-3-3"
GAIT3_VERSION = "go2w-gait3-climb-v4/10hz/65+3/6-6-6-3"
VALID_SKILL_SETS = ("default", "gait3")
DT = 0.02
SUBSTEPS = 5
GAIT_VX_LIMIT = 1.5
PREVIOUS_GAIT_VX_LIMIT = 2.0
CLIMB_VX_MAX = 1.5
LEVELS = 6


def planner_version(skill_set: str = "default", *, archive_jump: bool = False) -> str:
    if archive_jump:
        return ARCHIVE_VERSION
    return GAIT3_VERSION if skill_set == "gait3" else VERSION


@dataclass
class Rewards:
    progress: float = 0.5
    legacy_speed_terms: bool = False
    intermediate: float = 0.4
    finish: float = 3.0
    failure: float = 5.0
    time: float = 0.2
    load: float = 0.1
    power: float = 0.2
    leg_vel: float = 0.0
    angular: float = 0.02
    angular_pitch: float = 0.005
    impact: float = 0.1
    impact_threshold: float = 1.5
    base_collision: float = 0.0
    leg_collision: float = 0.0
    pit_contact: float = 0.05  # Fixed cost per control tick for any of the three pit contacts.
    pit_wall: float = 0.0  # Legacy depth-weighted wall-only rate per second.


@dataclass
class CourseConfig:
    window_size: int = 8
    promote_wins: int = 6
    demote_wins: int = 2
    hold_steps: int = 15
    support_steps: int = 10  # Only used by non-strict gates in historical runs.
    # Horizontal root-to-goal distance in metres. None preserves legacy area-only scoring.
    goal_radii: list[float] | None = field(default_factory=lambda: [0.80, 0.65, 0.50, 0.40, 0.30, 0.20])
    # V1 used narrower sampling, sideways bridge starts and held intermediate gates.
    # V2 exposed successive waypoints. V3 exposes only the exit and scores physical gates.
    navigation_version: int = 3
    # Horizontal speed in m/s. None is reserved for legacy arrival-only checkpoints.
    final_stop_speed: float | None = 0.2
    strict_finish: bool = True
    terminate_pit_contacts: bool = False

    def validate(self):
        counts = (self.window_size, self.promote_wins, self.demote_wins, self.hold_steps, self.support_steps)
        if any(type(v) is not int for v in counts):
            raise ValueError("Course counts must be integers")
        if type(self.navigation_version) is not int or self.navigation_version not in (1, 2, 3):
            raise ValueError("navigation_version must be 1, 2 or 3")
        if type(self.strict_finish) is not bool:
            raise ValueError("strict_finish must be a boolean")
        if type(self.terminate_pit_contacts) is not bool:
            raise ValueError("terminate_pit_contacts must be a boolean")
        radii = self.goal_radii
        speed = self.final_stop_speed
        if speed is not None and (
            type(speed) not in (int, float) or not math.isfinite(speed) or speed <= 0 or radii is None
        ):
            raise ValueError("final_stop_speed requires a positive speed and configured goal radii")
        if radii is not None and (
            not isinstance(radii, (list, tuple))
            or len(radii) != LEVELS
            or any(type(r) not in (int, float) or not math.isfinite(r) or r <= 0 for r in radii)
            or any(a < b for a, b in zip(radii, radii[1:]))
        ):
            raise ValueError(f"goal_radii must contain {LEVELS} positive, non-increasing distances in metres")
        if (
            not 0 <= self.demote_wins < self.promote_wins <= self.window_size
            or not 1 <= self.support_steps <= self.hold_steps
        ):
            raise ValueError("Invalid episode thresholds or support window")


def read_mapping(path):
    text = path.read_text(encoding="utf-8")
    values = json.loads(text) if path.suffix == ".json" else yaml.safe_load(text)
    if not isinstance(values, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return values


@lru_cache(maxsize=None)
def _profile(terrain):
    if terrain not in TERRAINS:
        raise ValueError(f"Unknown terrain {terrain}")
    profile = read_mapping(CONFIG_ROOT / "terrains" / (PROFILE_NAMES.get(terrain, terrain) + ".yaml"))
    if profile.get("terrain") != terrain:
        raise ValueError(f"Wrong terrain in profile for {terrain}")
    return profile


def default_geometry(terrain):
    return deepcopy(_profile(terrain)["geometry"])


# The original 10 Hz checkpoints predate configurable meshes. Keep their geometry
# independent of any subsequent edits to terrain profiles.
_LEGACY_GEOMETRY = {
    "boxes": {"height": 0.05, "increment": 0.03},
    "flat": {},
    "gap": {"widths": [0.4, 0.4, 0.45, 0.5, 0.55, 0.6], "depth": 1.0},
    "high_platform": {"heights": [0.2, 0.25, 0.3, 0.4, 0.5, 0.6]},
    "low_pass": {"clearance": 0.65, "decrement": 0.05},
    "random_rough": {"amplitude": 0.015, "increment": 0.007},
    "hf_pyramid_slope": {"rise": 0.12, "increment": 0.056},
    "hf_pyramid_slope_inv": {"rise": 0.12, "increment": 0.056},
    "pyramid_stairs": {"height": 0.05, "increment": 0.03},
    "pyramid_stairs_inv": {"height": 0.05, "increment": 0.03},
}


def resolve_run(terrain, path, saved):
    """Resume never merges fresh YAML into a saved experiment."""
    if saved is not None:
        settings = deepcopy(saved["config"])
        for legacy_key in ("terrains", "terrain_env_counts", "geometries"):
            settings.pop(legacy_key, None)
        reward = settings.setdefault("reward", {})
        # Preserve the scoring of checkpoints from before general power/anisotropic-angular/impact-deadzone terms.
        reward.pop("skill_switch", None)
        reward.setdefault("base_collision", 0.0)
        reward.setdefault("leg_collision", 0.0)
        reward.setdefault("pit_contact", 0.0)
        reward.setdefault("pit_wall", 0.0)
        reward.setdefault("leg_vel", 0.0)
        reward.setdefault("power", 0.0)
        reward.setdefault("angular_pitch", reward.get("angular", 0.02))
        reward.setdefault("impact_threshold", 1.0)
        if "speed" in reward or "target_speed" in reward:
            reward.pop("speed", None)
            reward.pop("target_speed", None)
            warnings.warn(
                "Legacy checkpoint: using uncapped progress and no speed penalty. Returns differ from the old scoring.",
                stacklevel=2,
            )
        if "geometry" not in settings:
            terrain_key = settings["terrain"]
            settings["geometry"] = (
                deepcopy(_LEGACY_GEOMETRY[terrain_key]) if terrain_key in _LEGACY_GEOMETRY else default_geometry(terrain_key)
            )
        settings.setdefault("course", {}).setdefault("goal_radii", None)
        settings["course"].setdefault("navigation_version", 1)
        settings["course"].setdefault("final_stop_speed", None)
        settings["course"].setdefault("strict_finish", False)
        settings["course"].setdefault("terminate_pit_contacts", True)
        settings["course"].pop("explore_fraction", None)
        settings.setdefault("legacy_skill_commands", True)
        settings.setdefault("gait_vx_max", PREVIOUS_GAIT_VX_LIMIT)
        settings.setdefault("climb_vx_max", 1.0)  # Checkpoints predating the wider command range.
        settings.setdefault("randomize_navigation", False)
        settings.setdefault("disable_jump", False)
        settings.setdefault("disable_climb", False)
        settings.setdefault("skill_set", "default")
        ppo = deepcopy(saved["ppo"])
        ppo.pop("skill_explore_eps", None)
        return settings, ppo
    overlay = read_mapping(path) if path else {}
    if terrain and overlay.get("terrain", terrain) != terrain:
        if "geometry" in overlay:
            raise ValueError("--terrain conflicts with terrain-specific geometry")
        overlay["terrain"] = terrain
    terrain = terrain or overlay.get("terrain")
    if not terrain:
        raise ValueError("Specify a terrain")
    settings = {}
    for values in (
        read_mapping(CONFIG_ROOT / "base.yaml"),
        read_mapping(CONFIG_ROOT / "skills.yaml"),
        read_mapping(CONFIG_ROOT / "perception.yaml"),
        _profile(terrain),
        overlay,
    ):
        for key, value in values.items():
            if key in ("reward", "course", "geometry", "ppo"):
                settings[key] = {**settings.get(key, {}), **deepcopy(value)}
            else:
                settings[key] = value
    if settings["course"].get("final_stop_speed") is None:
        raise ValueError("New Planner runs require final_stop_speed")
    if settings["course"].get("strict_finish") is not True:
        raise ValueError("New Planner runs require strict_finish")
    ppo = {**read_mapping(CONFIG_ROOT / "ppo.yaml"), **settings.pop("ppo", {})}
    return settings, ppo


@dataclass
class PlannerConfig:
    terrain: str = "flat"
    num_envs: int = 160
    seed: int = 42
    rank: int = 0
    map_seed: int = 123
    variants: int = 4
    split: str = "train"
    initial_level: int = 0
    nav_level: int | None = None
    randomize_navigation: bool = True
    legacy_skill_commands: bool = False
    curriculum: bool = True
    single_robot_playback: bool = False
    timeout: float = 30.0
    skill_set: str = "default"
    categorical_gait: bool = False
    disable_jump: bool = False
    disable_climb: bool = False
    rolling_hold: float = 0.4
    gait_vx_max: float = GAIT_VX_LIMIT
    climb_vx_max: float = CLIMB_VX_MAX
    pointcloud_dr: bool = False
    vision_delay_min_steps: int = -1
    vision_delay_max_steps: int = -1
    scan_delta: bool = True
    sensor_batch_size: int = 1024
    reward: Rewards = field(default_factory=Rewards)

    geometry: dict = field(default_factory=dict)
    course: CourseConfig = field(default_factory=CourseConfig)

    def __post_init__(self):
        if self.terrain in TERRAINS and self.terrain != "flat" and not self.geometry:
            self.geometry = default_geometry(self.terrain)

    @classmethod
    def from_mapping(cls, values):
        mapped = dict(values)
        for legacy_key in ("terrains", "terrain_env_counts", "geometries"):
            mapped.pop(legacy_key, None)
        course = dict(mapped.get("course", {}))
        course.pop("explore_fraction", None)
        return cls(
            **{
                **mapped,
                "reward": Rewards(**mapped.get("reward", {})),
                "course": CourseConfig(**course),
            }
        )

    def validate_training(self):
        self.validate()
        if self.skill_set != "default" or self.disable_jump or self.disable_climb:
            raise ValueError("Planner training requires V3 Gait + Climb with no skill masks")

    def validate(self):
        if self.terrain not in TERRAINS or self.split not in SPLITS:
            raise ValueError("Select one terrain and one layout split")
        if not 0 <= self.initial_level < LEVELS or self.split != "train" and self.curriculum:
            raise ValueError("Invalid level or curriculum on held-out split")
        if min(self.num_envs, self.variants, self.sensor_batch_size) < 1 or self.timeout < 0.1 or self.rolling_hold < 0:
            raise ValueError("Invalid environment size or time budget")
        lo, hi = self.vision_delay_min_steps, self.vision_delay_max_steps
        if (lo, hi) != (-1, -1) and not 0 <= lo <= hi <= SUBSTEPS:
            raise ValueError("Delivery delay must be 0..5 low-level ticks")

        if self.gait_vx_max not in (GAIT_VX_LIMIT, PREVIOUS_GAIT_VX_LIMIT):
            raise ValueError("gait_vx_max must be 1.5 m/s or 2.0 m/s for archived checkpoints")
        if isinstance(self.climb_vx_max, bool) or self.climb_vx_max not in (1.0, CLIMB_VX_MAX):
            raise ValueError("climb_vx_max must match the original 1.0 or current 1.5 m/s interface")
        self.course.validate()
        if self.skill_set not in VALID_SKILL_SETS:
            raise ValueError(f"Unknown skill_set: {self.skill_set}")
        if self.skill_set == "gait3" and (self.categorical_gait or self.legacy_skill_commands):
            raise ValueError("skill_set='gait3' is incompatible with categorical_gait and legacy_skill_commands")
        if (
            type(self.randomize_navigation) is not bool
            or type(self.legacy_skill_commands) is not bool
            or type(self.disable_jump) is not bool
            or type(self.disable_climb) is not bool
        ):
            raise ValueError("randomize_navigation, legacy_skill_commands, disable_jump and disable_climb must be booleans")
        if self.nav_level is not None and (
            type(self.nav_level) is not int or not 0 <= self.nav_level < LEVELS or self.curriculum
        ):
            raise ValueError("A fixed navigation level requires a fixed terrain level and a valid level index")
        for key, val in vars(self.reward).items():
            if key == "legacy_speed_terms":
                if type(val) is not bool:
                    raise ValueError("legacy_speed_terms must be a boolean")
                continue
            if type(val) not in (int, float) or not math.isfinite(val):
                raise ValueError(f"Invalid reward {key}")
            if key in ("pit_contact", "pit_wall") and val < 0:
                raise ValueError(f"{key} must be non-negative")
        if self.reward.pit_contact and self.reward.pit_wall:
            raise ValueError("pit_contact and legacy pit_wall cannot be combined")
        shapes = {
            "gap": {"widths", "depth"},
            "high_platform": {"heights"},
            "low_pass": {"clearance", "decrement"},
            "random_rough": {"amplitude", "increment"},
            "flat": set(),
            "bar": {"heights", "thickness"},
            "slanted_landing": {"widths", "angles_deg", "depth", "deck"},
            "stepping_stones": {"counts", "sides", "gaps", "offsets", "depth"},
            "boulder": {"heights", "top_spans"},
            "double_bridge": {"widths", "distances", "spacing", "depth"},
            "obstacle_field": {"counts", "widths", "height"},
        }
        if "slope" in self.terrain:
            # Checkpoints saved before the angle curriculum specify vertical rise in metres.
            expected = {"rise", "increment"} if "rise" in self.geometry else {"angles_deg"}
        else:
            expected = shapes.get(self.terrain, {"height", "increment"})
        if set(self.geometry) != expected:
            raise ValueError(f"Expected {expected} for {self.terrain}")
        for key, val in self.geometry.items():
            vector = key in ("widths", "heights", "angles_deg", "counts", "sides", "offsets", "gaps", "distances", "top_spans")
            vals = val if vector else [val]
            if (
                not isinstance(vals, (list, tuple))
                or len(vals) != (LEVELS if vector else 1)
                or any(
                    type(x) not in (float, int)
                    or not math.isfinite(x)
                    or x < 0
                    or (key == "angles_deg" and x >= 90)
                    or (key == "counts" and type(x) is not int)
                    or (x == 0 and key not in {"increment", "decrement", "offsets"})
                    for x in vals
                )
            ):
                raise ValueError(f"Invalid {key} for {self.terrain}")
        if self.terrain == "low_pass" and self.geometry["clearance"] - (LEVELS - 1) * self.geometry["decrement"] <= 0:
            raise ValueError("Nonpositive clearance")
