"""Closed-loop onboard supervisor Sim2Sim driving the compiled C++ `Guard/Planner/Cycle` + ONNX `Policy`."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import numpy as np

from control.controller import Policy, skill_tag
from control.model import verified_models
from inference.observations import geometry
from perception.frames import MS, estimate, floor_offset, goal_at

from .lidar_occ import OnboardMid360Emulator
from .native_slot import NativeSimSession
from .plant import MuJoCoGo2WPlant, STAND_Q_SDK
from .robot_xml import build_sim2sim_scene


@dataclass
class Sim2SimResult:
    terrain: str
    level: int
    abi: str
    planner_name: str
    lifecycle: str
    envelope_mode: str
    native_cpp_loop: bool
    success: bool
    park_status: str
    stop_reason: str
    native_cpp_reason: str
    native_settle_reason: str
    native_writes: int
    native_matched_echoes: int
    writes_at_fault: int
    policy_steps_50hz: int
    sim_duration_s: float
    waypoints_total: int
    waypoints_reached: int
    final_goal_dist_m: float
    min_walking_height_m: float
    max_tilt_deg: float
    max_scan_delta_norm: float
    floor_offset_m: float | None
    fault_triggered_at_step: int | None
    damping_writes: int
    damping_duration_ms: float
    damping_max_tilt_deg: float
    skill_counts: dict[str, int]
    video_path: str | None = None
    motion_detail: str | None = None


def _pose_tilt_deg(pose_w: np.ndarray) -> float:
    w, x, y, z = pose_w[3:]
    gz = -(w * w - x * x - y * y + z * z)
    return math.degrees(math.acos(max(-1.0, min(1.0, -gz))))


def _waypoint_support_specs(terrain: str, n_waypoints: int) -> list[tuple[tuple[str, ...], int, bool]]:
    """Map each terrain waypoint to `(support_geom_names, min_simultaneous_wheels, require_upright)` matching `support.py`."""
    if terrain == "stepping_stones":
        return [
            *(((f"stone_{i}",), 1, False) for i in range(max(0, n_waypoints - 1))),
            (("bank_far",), 2, False),
        ]
    if terrain == "high_platform":
        return [(("platform",), 4, True), (("ground_far",), 2, False)]
    if terrain == "slanted_landing":
        return [(("slanted_pad",), 1, False), (("bank_far",), 2, False)]
    if terrain == "low_pass":
        return [(("floor",), 1, False), (("floor",), 2, False)]
    if terrain in ("gap", "double_bridge"):
        return [(("bank_far",), 2, False)]
    if terrain in ("stairs_up", "slope_up"):
        return [(("top_deck",), 2, False)]
    if terrain in ("stairs_down", "slope_down"):
        return [(("ground_far",), 2, False)]
    return [(("floor",), 2, False) for _ in range(n_waypoints)]


def run_onboard_sim2sim(
    package_dir: Path | str,
    *,
    terrain: str = "flat",
    level: int = 3,
    planner_name: str | None = None,
    lifecycle: str = "walk",
    envelope: str = "strict_flat",
    cap: float = 1.5,
    flat_distance: float | None = None,
    use_flat_precheck_goal: bool = False,
    goal_y: float = 0.0,
    spawn_yaw: float = 0.0,
    goal_radius: float = 0.50,
    friction: float = 0.80,
    max_walk_seconds: float = 22.0,
    pointcloud_dr: bool = False,
    scan_delay_ms: tuple[int, int] = (0, 0),
    actuator_delay_ticks: int = 2,
    inject_fault_at_step: int | None = None,
    inject_fault_type: str = "veto",
    inject_second_estop_during_damping_ms: int | None = None,
    video_path: Path | str | None = None,
    seed: int = 42,
) -> Sim2SimResult:
    """Run closed-loop MuJoCo Sim2Sim using exported ONNX models, `hardware/control/`, and compiled C++ `Guard`."""
    if lifecycle not in ("full", "walk"):
        raise ValueError("lifecycle must be 'full' (500 Hz compiled C++ Guard/Planner/Cycle) or 'walk'")
    if envelope not in ("strict_flat", "parkour"):
        raise ValueError("envelope must be 'strict_flat' (default) or explicit 'parkour'")
    if inject_fault_type not in ("veto", "estop", "ownership", "no_echo"):
        raise ValueError("inject_fault_type must be 'veto', 'estop', 'ownership', or 'no_echo'")
    if (inject_fault_at_step is not None or inject_second_estop_during_damping_ms is not None) and lifecycle != "full":
        raise ValueError("fault injection requires lifecycle='full' (compiled 500 Hz C++ Guard)")

    use_strict = (envelope != "parkour")
    envelope_mode = "strict_flat" if use_strict else "parkour"
    startup_ramp = 50 if use_strict else 0

    scene_xml, waypoints, _ = build_sim2sim_scene(
        terrain=terrain,
        level=level,
        flat_distance=flat_distance,
        goal_y=goal_y,
        spawn_yaw=spawn_yaw,
        friction=friction,
        seed=seed,
    )
    plant = MuJoCoGo2WPlant(
        scene_xml,
        init_pose=("folded" if lifecycle == "full" else "standing"),
        actuator_delay_ticks=actuator_delay_ticks,
    )
    lidar = OnboardMid360Emulator(
        plant,
        pointcloud_dr=pointcloud_dr,
        scan_delay_ms=scan_delay_ms,
        allow_pitched_parkour=(not use_strict),
        seed=seed,
    )

    renderer = None
    writer = None
    if video_path is not None:
        import imageio

        video_path = Path(video_path)
        video_path.parent.mkdir(parents=True, exist_ok=True)
        renderer = plant._mj.Renderer(plant.model, height=544, width=960)
        writer = imageio.get_writer(str(video_path), fps=25, codec="libx264", quality=7)

    def maybe_record_frame(frame_idx: int) -> None:
        if renderer is None or writer is None:
            return
        cam = plant._mj.MjvCamera()
        plant._mj.mjv_defaultFreeCamera(plant.model, cam)
        pose = plant.root_pose_w()
        cam.lookat[:] = [pose[0] + 0.6, pose[1], max(0.35, pose[2])]
        cam.distance = 3.4
        cam.elevation = -20.0
        cam.azimuth = 135.0
        renderer.update_scene(plant.data, camera=cam)
        writer.append_data(renderer.render())

    measured_floor_dz: float | None = None
    fault_triggered_step: int | None = None
    writes_at_fault = 0
    damping_writes = 0
    damping_duration_ms = 0.0
    damping_max_tilt_deg = 0.0
    native_cpp_reason = "none"
    native_settle_reason = "none"
    native_writes = 0
    native_matched = 0

    try:
        # Capture two genuine 100 ms-separated scans BEFORE arming (in folded pose for `full`, standing for `walk`)
        if lifecycle == "full":
            passive_hold = (np.zeros(16), np.zeros(16), np.zeros(16), np.full(16, 3.0))
            lidar.bootstrap_two_scans(step_hold_5ms=lambda: plant.step_physics_5ms(*passive_hold))
            if terrain == "flat":
                measured_floor_dz = float(floor_offset(lidar.rows))
                if use_flat_precheck_goal:
                    dist_1m = float(flat_distance) if flat_distance is not None else 1.0
                    waypoints = np.asarray(
                        [goal_at(lidar.rows[-1]["pose"], measured_floor_dz, distance=dist_1m)],
                        dtype=np.float32,
                    )
        else:
            kp_s = np.array([60.0, 80.0, 80.0] * 4 + [0.0] * 4)
            kd_s = np.array([5.0, 4.0, 4.0] * 4 + [3.0] * 4)
            lidar.bootstrap_two_scans(
                step_hold_5ms=lambda: plant.step_physics_5ms(STAND_Q_SDK, np.zeros(16), kp_s, kd_s)
            )

        t_sim_start_ns = int(plant.mono_ns)

        with verified_models(package_dir, backend="onnx", planner_name=planner_name) as nets:
            abi = nets["__abi__"]
            planner_name = nets["__planner__"]
            support_specs = _waypoint_support_specs(terrain, len(waypoints))
            wp_contact_ok = [False] * len(waypoints)
            policy: Policy | None = None

            def record_waypoint_contacts() -> None:
                if policy is None:
                    return
                idx = int(policy.waypoint_index)
                if 0 <= idx < len(support_specs):
                    geoms, min_wheels, req_upright = support_specs[idx]
                    z_tol = 0.22 if terrain == "slanted_landing" else 0.08
                    touched = plant.wheels_touching_geoms(
                        geoms,
                        surface_z=float(waypoints[idx][2]),
                        z_tol=z_tol,
                    )
                    pose_now = plant.root_pose_w()
                    w, x, y, z = pose_now[3:]
                    neg_gz = w * w - x * x - y * y + z * z
                    upright_ok = (not req_upright) or (neg_gz > 0.87758256)
                    zone_ok = True
                    if terrain == "low_pass" and idx == 0:
                        zone_ok = 4.0 <= float(pose_now[0]) <= 6.4
                    elif terrain == "low_pass" and idx == 1:
                        zone_ok = float(pose_now[0]) > 6.4
                    elif terrain == "bar":
                        zone_ok = float(pose_now[0]) > 4.02
                    elif terrain == "boxes":
                        zone_ok = float(pose_now[0]) > 6.80
                    if len(touched) >= min_wheels and upright_ok and zone_ok:
                        wp_contact_ok[idx] = True

            touch_intermediates = terrain in ("stepping_stones", "slanted_landing")
            policy = Policy(
                nets,
                waypoints,
                planner_name=planner_name,
                cap=cap,
                goal_radius=goal_radius,
                waypoint_radius=0.65,
                startup_ramp_steps=startup_ramp,
                check_elevation=True,
                strict_envelope=use_strict,
                waypoint_gate_fn=lambda idx, xy_ok: (
                    wp_contact_ok[idx] if touch_intermediates else (xy_ok and wp_contact_ok[idx])
                ),
            )
            record_waypoint_contacts()
            motion_detail = None
            skill_counts = {name: 0 for name in policy.h.skill_names}
            min_walk_h = float("inf")
            max_tilt_deg = 0.0
            max_sd_norm = 0.0
            stop_reason = "walk_limit"
            render_tick = 0

            if lifecycle == "full":
                # Execute the ACTUAL compiled C++ `Guard/Planner/Cycle` state machine at 500 Hz (2 ms)
                # coupled to 200 Hz (5 ms) MuJoCo physics and 50 Hz `slot_poll` / `slot_reply`.
                with NativeSimSession(parkour_mode=(not use_strict)) as native:
                    native.arm(t_sim_start_ns, plant.read_feedback())
                    active_cmd = (
                        np.zeros(16, dtype=np.float64),
                        np.zeros(16, dtype=np.float64),
                        np.zeros(16, dtype=np.float64),
                        np.full(16, 3.0, dtype=np.float64),
                    )
                    ready_since_ms: int | None = None
                    moving_start_ns: int | None = None
                    walk_budget_ns = int(round(max_walk_seconds * 1e9))
                    sole_ok = True
                    deliver_echo = True
                    last_token = 0
                    latched_key_bits = 0
                    last_sampled_tick = -1
                    max_total_ms = 64000
                    lidar_fault_reason: str | None = None

                    for ms_i in range(1, max_total_ms + 1):
                        now_ns = t_sim_start_ns + ms_i * MS
                        plant.set_goal_marker(waypoints[-1] if policy.final_goal_only else policy.goal)

                        if ms_i % 5 == 0:
                            plant.step_physics_5ms(*active_cmd)
                            plant.mono_ns = now_ns
                            record_waypoint_contacts()
                            try:
                                lidar.poll()
                            except Exception as exc:
                                lidar_fault_reason = f"inhibit:{exc}"
                            pose = plant.root_pose_w()
                            tilt = _pose_tilt_deg(pose)
                            st_cur = native.state()
                            if st_cur["stage"] == 3 or st_cur["settling"]:
                                max_tilt_deg = max(max_tilt_deg, tilt)
                            if st_cur["stage"] == 3 and not st_cur["settling"]:
                                min_walk_h = min(min_walk_h, float(pose[2]))
                            if st_cur["settling"]:
                                damping_max_tilt_deg = max(damping_max_tilt_deg, tilt)
                            if ms_i % 40 == 0:
                                maybe_record_frame(render_tick)
                                render_tick += 1

                        if ms_i % 2 == 0:
                            st = native.state()
                            if lidar_fault_reason is not None and st["phase"] != 5:
                                stop_reason = lidar_fault_reason
                                native.trip(now_ns, "input_veto")
                                st = native.state()

                            if st["stage"] == 3 and moving_start_ns is None:
                                moving_start_ns = now_ns
                            if (
                                moving_start_ns is not None
                                and st["stage"] == 3
                                and st["phase"] != 5
                                and policy.park.status != "observed_quiet"
                                and (now_ns - moving_start_ns) >= walk_budget_ns
                            ):
                                stop_reason = "walk_limit"
                                native.trip(now_ns, "walk_limit")
                                st = native.state()

                            fb = plant.read_feedback()
                            fb["mono"] = now_ns
                            cur_tick = int(fb["tick"])
                            desired_key = 0
                            # 1st F1 press (600..720 ms) to initiate C++ Cycle stand-up
                            if 600 <= ms_i < 720:
                                desired_key = native.F1_KEY
                            # 2nd F1 press once C++ Planner reaches Stage::ready (stage == 1)
                            if st["stage"] == 1:
                                if ready_since_ms is None:
                                    ready_since_ms = ms_i
                                elif 600 <= (ms_i - ready_since_ms) < 720:
                                    desired_key = native.F1_KEY

                            # Optional fault injection during active walking
                            if (
                                inject_fault_at_step is not None
                                and fault_triggered_step is None
                                and st["stage"] == 3
                                and policy.k == inject_fault_at_step
                            ):
                                if inject_fault_type == "veto":
                                    fault_triggered_step = int(policy.k)
                                    writes_at_fault = int(st["writes"])
                                    native.trip(now_ns, "input_veto")
                                elif inject_fault_type == "estop" and cur_tick != last_sampled_tick:
                                    fault_triggered_step = int(policy.k)
                                    writes_at_fault = int(st["writes"])
                                    desired_key = native.STOP_KEY
                                elif inject_fault_type == "ownership":
                                    fault_triggered_step = int(policy.k)
                                    writes_at_fault = int(st["writes"])
                                    sole_ok = False
                                elif inject_fault_type == "no_echo":
                                    fault_triggered_step = int(policy.k)
                                    writes_at_fault = int(st["writes"])
                                    deliver_echo = False

                            # Optional secondary L2+B emergency stop mid-damping
                            if (
                                st["settling"]
                                and inject_second_estop_during_damping_ms is not None
                                and (now_ns - st["settle_start_ns"]) >= inject_second_estop_during_damping_ms * MS
                            ):
                                desired_key = native.STOP_KEY

                            # Wireless pad payload inside LowState only changes on a new MCU LowState tick
                            if cur_tick != last_sampled_tick:
                                latched_key_bits = desired_key
                                last_sampled_tick = cur_tick

                            native.sample(now_ns, fb, key_bits=latched_key_bits)

                            st_after_sample = native.state()
                            if st_after_sample["phase"] != 5:
                                b_row = lidar.rows[-1]
                                token, issued_fb, meta = native.slot_poll(
                                    now_ns, int(b_row["arrival"]), int(b_row["done"])
                                )
                                if token > 0:
                                    if token != last_token + 1 or meta[2] != policy.k:
                                        native.trip(now_ns, "input_veto")
                                    else:
                                        last_token = token
                                        try:
                                            rows = lidar.pair_for(meta[4]) if (policy.k % 5 == 0) else None
                                            proposal = policy.predict(issued_fb, now_ns, rows)
                                        except Exception as exc:
                                            stop_reason = f"inhibit:{exc}"
                                            native.trip(now_ns, "input_veto")
                                            proposal = None
                                        else:
                                            if (policy.k - 1) % 5 == 0 and policy._last_pair is not None:
                                                est_p = estimate(*policy._last_pair, now_ns)
                                                _, sd = geometry(policy.goal, est_p, policy._last_pair[1]["pose"])
                                                max_sd_norm = max(max_sd_norm, float(np.linalg.norm(sd)))
                                            stopped = proposal is None
                                            if not stopped:
                                                sk_name = policy.h.skill_names[policy.h.skill]
                                                skill_counts[sk_name] = skill_counts.get(sk_name, 0) + 1
                                            native.slot_reply(now_ns, token, proposal, stopped, 0 if stopped else skill_tag(policy))

                            alive, wrote, cmd_out = native.write_step(
                                now_ns, sole_ok=sole_ok, deliver_echo=deliver_echo
                            )
                            if wrote:
                                active_cmd = cmd_out

                            if not alive:
                                st_end = native.state()
                                if (
                                    not st_end["settling"]
                                    and not st_end["settle_done"]
                                    and not st_end["settle_attempted"]
                                ):
                                    if native.begin_settling(now_ns):
                                        continue
                                break

                    st_final = native.state()
                    motion_detail = native.motion_detail()
                    native_cpp_reason = st_final["reason"]
                    native_settle_reason = st_final["settle_reason"]
                    native_writes = st_final["writes"]
                    native_matched = st_final["matched"]
                    damping_writes = st_final["settle_writes"]
                    if st_final["settle_writes"] > 0 and st_final["settle_last_write_ns"] >= st_final["settle_start_ns"]:
                        damping_duration_ms = round(
                            (st_final["settle_last_write_ns"] - st_final["settle_start_ns"] + 2 * MS) / 1e6, 2
                        )
                    if not stop_reason.startswith("inhibit:"):
                        stop_reason = native_cpp_reason
                    sim_elapsed_s = round((int(plant.mono_ns) - t_sim_start_ns) * 1e-9, 2)

            else:
                # Standing-start `walk` lifecycle for multi-terrain obstacle benchmarking (with 5 ms lidar & contact polling)
                max_steps = int(round(max_walk_seconds / 0.02))
                kp_p = np.array([40.0] * 12 + [0.0] * 4, dtype=np.float64)
                kd_p = np.array([1.0] * 12 + [0.5] * 4, dtype=np.float64)
                for step_k in range(max_steps):
                    plant.set_goal_marker(waypoints[-1] if policy.final_goal_only else policy.goal)
                    try:
                        lidar.poll()
                    except Exception as exc:
                        stop_reason = f"inhibit:{exc}"
                        break
                    fb = plant.read_feedback()
                    now_ns = int(plant.mono_ns)
                    rows = lidar.rows.copy() if (step_k % 5 == 0) else None
                    try:
                        proposal = policy.predict(fb, now_ns, rows)
                    except Exception as exc:
                        stop_reason = f"inhibit:{exc}"
                        break

                    if step_k % 5 == 0 and policy._last_pair is not None:
                        est_p = estimate(*policy._last_pair, now_ns)
                        _, sd = geometry(policy.goal, est_p, policy._last_pair[1]["pose"])
                        max_sd_norm = max(max_sd_norm, float(np.linalg.norm(sd)))

                    if proposal is None:
                        stop_reason = "parked_quiet"
                        break

                    sk_name = policy.h.skill_names[policy.h.skill]
                    skill_counts[sk_name] = skill_counts.get(sk_name, 0) + 1
                    phys = np.asarray(proposal, dtype=np.float64)
                    q_cmd = np.zeros(16, dtype=np.float64)
                    dq_cmd = np.zeros(16, dtype=np.float64)
                    q_cmd[:12] = phys[:12]
                    dq_cmd[12:] = phys[12:]
                    lidar_err = None
                    for _ in range(4):
                        plant.step_physics_5ms(q_cmd, dq_cmd, kp_p, kd_p)
                        record_waypoint_contacts()
                        try:
                            lidar.poll()
                        except Exception as exc:
                            lidar_err = f"inhibit:{exc}"
                            break
                    if lidar_err is not None:
                        stop_reason = lidar_err
                        break

                    pose = plant.root_pose_w()
                    min_walk_h = min(min_walk_h, float(pose[2]))
                    tilt = _pose_tilt_deg(pose)
                    max_tilt_deg = max(max_tilt_deg, tilt)
                    if step_k % 2 == 0:
                        maybe_record_frame(render_tick)
                        render_tick += 1
                    if tilt > (30.0 if use_strict else 72.0) or pose[2] < -0.35:
                        stop_reason = "fall_or_pit"
                        break

                native_cpp_reason = stop_reason
                sim_elapsed_s = round((int(plant.mono_ns) - t_sim_start_ns) * 1e-9, 2)

            record_waypoint_contacts()
            final_pose = plant.root_pose_w()
            final_dist = float(np.linalg.norm(waypoints[-1][:2] - final_pose[:2]))
            final_z_rel = float(final_pose[2] - waypoints[-1][2])
            max_stop_dist = max(0.75, goal_radius + 0.55 * (policy.park.ticks / 50.0) * max(1.0, cap))
            final_geoms, final_min_wheels, _ = support_specs[-1]
            final_wheels_grounded = (
                len(
                    plant.wheels_touching_geoms(
                        final_geoms,
                        surface_z=float(waypoints[-1][2]),
                        z_tol=0.08,
                    )
                )
                >= final_min_wheels
            )
            final_wp_completed = (
                policy.waypoint_index + 1 == len(waypoints)
                and all(wp_contact_ok)
                and final_wheels_grounded
                and policy.park.entered_goal
                and policy.park.status == "observed_quiet"
                and final_dist <= max_stop_dist
                and (0.04 < final_z_rel < 0.85)
            )
            wp_reached = sum(1 for i in range(int(policy.waypoint_index)) if wp_contact_ok[i]) + (
                1 if final_wp_completed else 0
            )
            expected_terminal = "cycle_complete" if lifecycle == "full" else "parked_quiet"
            native_ok = (
                True
                if lifecycle != "full"
                else (native_writes > 6000 and native_matched == native_writes)
            )
            succeeded = (
                inject_fault_at_step is None
                and stop_reason == expected_terminal
                and policy.park.status == "observed_quiet"
                and wp_reached == len(waypoints)
                and final_dist <= max_stop_dist
                and max_tilt_deg < (30.0 if use_strict else 72.0)
                and native_ok
            )
            return Sim2SimResult(
                terrain=terrain,
                level=int(level),
                abi=abi,
                planner_name=planner_name,
                lifecycle=lifecycle,
                envelope_mode=envelope_mode,
                native_cpp_loop=(lifecycle == "full"),
                success=bool(succeeded),
                park_status=policy.park.status,
                stop_reason=stop_reason,
                motion_detail=motion_detail,
                native_cpp_reason=native_cpp_reason,
                native_settle_reason=native_settle_reason,
                native_writes=int(native_writes),
                native_matched_echoes=int(native_matched),
                writes_at_fault=int(writes_at_fault),
                policy_steps_50hz=int(policy.k),
                sim_duration_s=sim_elapsed_s,
                waypoints_total=len(waypoints),
                waypoints_reached=int(wp_reached),
                final_goal_dist_m=round(final_dist, 4),
                min_walking_height_m=round(0.0 if not math.isfinite(min_walk_h) else min_walk_h, 4),
                max_tilt_deg=round(max_tilt_deg, 2),
                max_scan_delta_norm=round(max_sd_norm, 4),
                floor_offset_m=(None if measured_floor_dz is None else round(measured_floor_dz, 4)),
                fault_triggered_at_step=fault_triggered_step,
                damping_writes=int(damping_writes),
                damping_duration_ms=round(damping_duration_ms, 2),
                damping_max_tilt_deg=round(damping_max_tilt_deg, 2),
                skill_counts=skill_counts,
                video_path=(str(video_path) if video_path is not None else None),
            )
    finally:
        if writer is not None:
            writer.close()
        if renderer is not None:
            renderer.close()
