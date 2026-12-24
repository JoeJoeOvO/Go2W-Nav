"""CLI runner for Go2W onboard deployment Sim2Sim (exports ONNX bundle if needed, runs MuJoCo closed loop)."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
HARDWARE = ROOT / "hardware"
for p in (str(HARDWARE), str(HARDWARE / "inference"), str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from sim2sim.terrain import TERRAIN_FRICTION, add_terrain_args
from sim2sim.supervisor import run_onboard_sim2sim


def _fault_verification_passed(result, expected_step: int, fault_type: str) -> bool:
    if (
        not result.native_cpp_loop
        or result.lifecycle != "full"
        or result.fault_triggered_at_step != expected_step
        or result.success
        or result.writes_at_fault < 3000
    ):
        return False
    if fault_type == "veto":
        return (
            result.stop_reason == "input_veto"
            and result.native_cpp_reason == "input_veto"
            and result.native_settle_reason == "settle_complete"
            and 749 <= result.damping_writes <= 750
            and result.native_writes == result.writes_at_fault + result.damping_writes
            and result.damping_duration_ms >= 1498.0
            and result.native_matched_echoes == result.native_writes
        )
    if fault_type == "estop":
        return (
            result.stop_reason == "L2+B"
            and result.native_cpp_reason == "L2+B"
            and result.native_settle_reason in ("none", "L2+B")
            and result.damping_writes == 0
            and result.native_writes == result.writes_at_fault
            and result.native_matched_echoes == result.native_writes
        )
    if fault_type == "ownership":
        return (
            result.stop_reason == "ownership"
            and result.native_cpp_reason == "ownership"
            and result.native_settle_reason == "none"
            and result.damping_writes == 0
            and result.native_writes == result.writes_at_fault
            and result.native_matched_echoes == result.native_writes
        )
    if fault_type == "no_echo":
        unmatched = result.native_writes - result.native_matched_echoes
        return (
            result.stop_reason in ("echo_timeout", "missing_echo")
            and result.native_cpp_reason in ("echo_timeout", "missing_echo")
            and result.native_settle_reason == "none"
            and result.damping_writes == 0
            and result.native_writes > result.writes_at_fault
            and 1 <= unmatched <= 12
        )
    return False


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--package", type=Path, required=True, help="Exported ONNX package dir (auto-exported if absent)")
    p.add_argument("--abi", choices=("v3", "v4"),
                   help="New packages default to V3 Gait/Climb. Existing packages keep their ABI unless a matching version is requested.")
    p.add_argument("--planner", help="Planner engine (default: selected checkpoint or published mixed)")
    add_terrain_args(p)
    p.add_argument("--lifecycle", choices=("walk", "full"), default=None)
    p.add_argument("--envelope", choices=("strict_flat", "parkour"), default="strict_flat")
    p.add_argument("--cap", type=float, default=1.5, help="Forward command cap m/s (1.5 default strict trial, 2.4 parkour)")
    p.add_argument("--flat-distance", type=float, default=None)
    p.add_argument("--use-flat-precheck-goal", action="store_true")
    p.add_argument("--goal-y", type=float, default=0.0)
    p.add_argument("--spawn-yaw", type=float, default=0.0)
    p.add_argument("--goal-radius", type=float, default=0.50)
    p.add_argument("--friction", type=float, default=TERRAIN_FRICTION)
    p.add_argument("--max-seconds", type=float, default=22.0)
    p.add_argument("--pointcloud-dr", action="store_true")
    p.add_argument("--scan-delay-ms", nargs=2, type=int, default=[0, 0], metavar=("MIN_MS", "MAX_MS"))
    p.add_argument("--actuator-delay-ticks", type=int, default=2)
    p.add_argument("--inject-fault-at-step", type=int, default=None)
    p.add_argument("--inject-fault-type", choices=("veto", "estop", "ownership", "no_echo"), default="veto")
    p.add_argument("-- video", dest="video_legacy", help=argparse.SUPPRESS)
    p.add_argument("--video", type=Path, default=None)
    p.add_argument("--output-json", type=Path, default=None)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.inject_fault_at_step is not None:
        if args.lifecycle == "walk":
            p.error("--inject-fault-at-step requires --lifecycle full (native 500 Hz C++ Guard)")
        resolved_lifecycle = "full"
    else:
        resolved_lifecycle = args.lifecycle or "walk"

    if not args.package.exists():
        from inference.export import DEFAULT_ABI, export

        abi = args.abi or DEFAULT_ABI
        print(f"Exporting {abi.upper()} ONNX deployment bundle to {args.package} ...", flush=True)
        export(args.package, abi=abi)
    elif args.abi is not None:
        from inference.runtime import ABI, ABI_V4

        expected = {"v3": ABI, "v4": ABI_V4}[args.abi]
        # Refuse a conflicting request before starting the simulation. The loader
        # independently verifies the entire bundle, including model digests.
        manifest = json.loads((args.package / "manifest.json").read_text())
        if manifest.get("abi") != expected:
            p.error(f"--abi {args.abi} does not match the existing package: {args.package}")

    result = run_onboard_sim2sim(
        args.package,
        terrain=args.terrain,
        level=args.level,
        planner_name=args.planner,
        lifecycle=resolved_lifecycle,
        envelope=args.envelope,
        cap=args.cap,
        flat_distance=args.flat_distance,
        use_flat_precheck_goal=args.use_flat_precheck_goal,
        goal_y=args.goal_y,
        spawn_yaw=args.spawn_yaw,
        goal_radius=args.goal_radius,
        friction=args.friction,
        max_walk_seconds=args.max_seconds,
        pointcloud_dr=args.pointcloud_dr,
        scan_delay_ms=tuple(args.scan_delay_ms),
        actuator_delay_ticks=args.actuator_delay_ticks,
        inject_fault_at_step=args.inject_fault_at_step,
        inject_fault_type=args.inject_fault_type,
        video_path=args.video,
        seed=args.seed,
        variant=args.variant,
        split=args.split,
        map_seed=args.map_seed,
        navigation_seed=args.navigation_seed,
    )
    payload = asdict(result)
    print(json.dumps(payload, indent=2), flush=True)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2) + "\n")
    if args.inject_fault_at_step is not None:
        return 0 if _fault_verification_passed(result, args.inject_fault_at_step, args.inject_fault_type) else 1
    return 0 if result.success else 1


if __name__ == "__main__":
    raise SystemExit(main())
