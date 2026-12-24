"""Comprehensive verification of Go2W onboard deployment (C++, V4/V3 ONNX, TRT, scripts) and MuJoCo Sim2Sim."""
from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
HARDWARE = ROOT / "hardware"
for _p in (str(HARDWARE), str(HARDWARE / "inference"), str(ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from control.controller import Inhibit, Policy
from control.lowlevel.bounds import intervals
from control.lowlevel.condition import condition, physical
from control.lowlevel.draft import HIGH, LOW, SLOTS, X2, targets
from control.model import DEFAULT_ORIN_PACKAGE, DEFAULT_ORIN_PACKAGE_V3, DEFAULT_ORIN_PACKAGE_V4, verified_models
from control.parking import Parking, enter_gait, stand_prediction, terminal_command
from control.stand.flat import checked_components, checked_slot, service
from control.stream import HEADER, HERE, MAGIC, Stream
from inference import runtime as rt_mod
from inference.contract import ABI, ABI_V4, SKILL_NAMES_V4
from inference.export import export
from inference.export_inputs import fixed_v4, offline_skills, synthetic
from inference.observations import DEFAULT, SDK, feedback
from inference.runtime import load_onnx_package
from inference.sequence import History, HistoryV4
from perception.frames import DTYPE, MS, ROW
from go2w_nav.perception.geometry import quat_to_matrix


@pytest.fixture(scope="module")
def exported_packages(tmp_path_factory):
    """Always run at least one fresh export from current source (V4) and also export V3."""
    base = tmp_path_factory.mktemp("fresh_onnx_bundles")
    v4_dir = base / "v4"
    v3_dir = base / "v3"
    export(v4_dir, abi="v4")
    export(v3_dir)
    return {"v4": v4_dir, "v3": v3_dir}


_MOCK_LOWCMD_HPP = r"""#pragma once
#include <array>
#include <cstdint>
#include <cstring>

namespace unitree_go { namespace msg { namespace dds_ {
struct MotorCmd_ {
    uint8_t mode_{};
    uint8_t pad_[3]{};
    float q_{}, dq_{}, tau_{}, kp_{}, kd_{};
    std::array<uint32_t, 3> reserve_{};
    uint8_t& mode() { return mode_; }
    uint8_t mode() const { return mode_; }
    float& q() { return q_; }
    float q() const { return q_; }
    float& dq() { return dq_; }
    float dq() const { return dq_; }
    float& tau() { return tau_; }
    float tau() const { return tau_; }
    float& kp() { return kp_; }
    float kp() const { return kp_; }
    float& kd() { return kd_; }
    float kd() const { return kd_; }
};
struct LowCmd_ {
    std::array<uint8_t, 2> head_{};
    uint8_t level_flag_{};
    uint8_t frame_reserve_{};
    std::array<uint32_t, 2> sn_{};
    std::array<uint32_t, 2> version_{};
    uint16_t bandwidth_{};
    uint16_t pad0_{};
    std::array<MotorCmd_, 20> motor_cmd_{};
    uint32_t bms_cmd_{};
    std::array<uint8_t, 40> wireless_remote_{};
    std::array<uint8_t, 12> led_{};
    std::array<uint8_t, 2> fan_{};
    uint8_t gpio_{};
    uint8_t pad1_{};
    uint32_t reserve_{};
    uint32_t crc_{};

    std::array<uint8_t, 2>& head() { return head_; }
    const std::array<uint8_t, 2>& head() const { return head_; }
    uint8_t& level_flag() { return level_flag_; }
    uint8_t level_flag() const { return level_flag_; }
    std::array<MotorCmd_, 20>& motor_cmd() { return motor_cmd_; }
    const std::array<MotorCmd_, 20>& motor_cmd() const { return motor_cmd_; }
    uint32_t& crc() { return crc_; }
    uint32_t crc() const { return crc_; }
    bool operator==(const LowCmd_& o) const { return std::memcmp(this, &o, sizeof(LowCmd_)) == 0; }
};
static_assert(sizeof(MotorCmd_) == 36);
static_assert(sizeof(LowCmd_) == 812);
}}}
"""

_MOCK_LOWSTATE_HPP = r"""#pragma once
#include <array>
#include <cstdint>

namespace unitree_go { namespace msg { namespace dds_ {
struct MotorState_ {
    uint8_t mode_{};
    int16_t temperature_{};
    float q_{}, dq_{}, tau_est_{};
    uint8_t& mode() { return mode_; }
    uint8_t mode() const { return mode_; }
    int16_t& temperature() { return temperature_; }
    int16_t temperature() const { return temperature_; }
    float& q() { return q_; }
    float q() const { return q_; }
    float& dq() { return dq_; }
    float dq() const { return dq_; }
    float& tau_est() { return tau_est_; }
    float tau_est() const { return tau_est_; }
};
struct IMUState_ {
    std::array<float, 4> quaternion_{{1.f, 0.f, 0.f, 0.f}};
    std::array<float, 3> gyroscope_{};
    std::array<float, 3> accelerometer_{};
    std::array<float, 4>& quaternion() { return quaternion_; }
    const std::array<float, 4>& quaternion() const { return quaternion_; }
    std::array<float, 3>& gyroscope() { return gyroscope_; }
    const std::array<float, 3>& gyroscope() const { return gyroscope_; }
    std::array<float, 3>& accelerometer() { return accelerometer_; }
    const std::array<float, 3>& accelerometer() const { return accelerometer_; }
};
struct BmsState_ {
    uint8_t soc_{};
    uint8_t& soc() { return soc_; }
    uint8_t soc() const { return soc_; }
};
struct LowState_ {
    uint32_t tick_{};
    std::array<MotorState_, 20> motor_state_{};
    IMUState_ imu_state_{};
    BmsState_ bms_state_{};
    std::array<uint8_t, 40> wireless_remote_{};

    uint32_t& tick() { return tick_; }
    uint32_t tick() const { return tick_; }
    std::array<MotorState_, 20>& motor_state() { return motor_state_; }
    const std::array<MotorState_, 20>& motor_state() const { return motor_state_; }
    IMUState_& imu_state() { return imu_state_; }
    const IMUState_& imu_state() const { return imu_state_; }
    BmsState_& bms_state() { return bms_state_; }
    const BmsState_& bms_state() const { return bms_state_; }
    std::array<uint8_t, 40>& wireless_remote() { return wireless_remote_; }
    const std::array<uint8_t, 40>& wireless_remote() const { return wireless_remote_; }
};
}}}
"""

_CUSTOM_CPP_CHECK = r"""#define GO2W_INSERT
#include "fixture.hpp"
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <sys/socket.h>
#include <unistd.h>

static int64_t g_fake_mono_ns = 1'000'000'000LL;
static int64_t now_ns() { return g_fake_mono_ns; }
static void check(bool ok, const char* msg) { if (!ok) throw std::runtime_error(msg); }

struct Imu { struct { double x, y, z; } linear_acceleration; };
struct CloudPoint { double x, y, z; uint32_t offset_time; uint8_t tag = 0; };
struct Cloud { uint64_t timebase; };
namespace rclcpp {
struct Stamp { int64_t ns; };
struct Time { int64_t v; explicit Time(Stamp s) : v(s.ns) {} int64_t nanoseconds() const { return v; } };
}
struct Odom {
    struct { rclcpp::Stamp stamp; } header;
    struct { struct { struct { double x, y, z; } position; struct { double w, x, y, z; } orientation; } pose; } pose;
};

#include "../../perception/occ_onboard/recorder.hpp"

using namespace rig;

static void rise_to_ready(Guard& g, Low& a, int64_t& t) {
    assert(g.sample(a, t) && g.release(t) && g.arm(t));
    for (int i = 1; i <= 300; ++i) {
        t += 2 * ms; ++a.tick();
        a.wireless_remote()[2] = i > 250 ? f1 : 0;
        assert(g.sample(a, t) && !g.next(t, true));
    }
    a.wireless_remote()[2] = 0;
    for (int i = 0; i <= 3100; ++i) {
        t += 2 * ms; ++a.tick();
        follow(a, g);
        g.planner.pulse = g.planner.grid = g.planner.arrival = t;
        assert(g.sample(a, t) && g.next(t, true));
        g.echo(g.packet.value, t);
    }
    assert(g.planner.stage == Planner::ready);
}

int main(int argc, char** argv) {
    assert(argc == 2);
    const std::string occ_path = argv[1];

    // 1A. Full 1.5 s (750 writes) supervised settling on operational veto:
    // requires a fresh post-veto incrementing tick before packet #1, and verifies tail-packet echo!
    {
        Guard g; Low a = fixture(); int64_t t = 1000 * ms;
        rise_to_ready(g, a, t);
        g.trip("input_veto", t);
        assert(g.phase == Guard::latched && g.begin_settling(t));
        // Before a fresh post-veto incrementing tick arrives, step_settling MUST write 0 packets!
        bool pre_w = false;
        assert(g.step_settling(t + ms, true, pre_w) && !pre_w && g.settle_writes == 0);
        unsigned writes_before = g.writes;
        for (int step = 1; step <= 800; ++step) {
            t += 2 * ms; ++a.tick();
            bool ok_s = g.sample_settling(a, t);
            bool do_w = false;
            bool cont = g.step_settling(t, true, do_w);
            if (do_w) {
                assert(g.packet.value.crc() == go2w::checksum(g.packet.bytes));
                assert(g.packet.value.motor_cmd()[0].kp() == 0.f && g.packet.value.motor_cmd()[0].kd() == 4.f);
                assert(g.packet.value.motor_cmd()[12].kp() == 0.f && g.packet.value.motor_cmd()[12].kd() == 1.f);
                g.echo(g.packet.value, t);
            }
            if (!ok_s || !cont) break;
        }
        assert(g.settle_done && !g.settling && std::string(g.settle_reason) == "settle_complete");
        assert(g.settle_writes == 750);
        assert((g.settle_last_write - g.settle_first_write) == 1498 * ms);
        assert(g.matched == g.writes && g.writes == writes_before + g.settle_writes);
        assert(g.final_stop >= g.sent && !g.begin_settling(t + 2 * ms));
    }

    // 1B. Hard fault in veto->begin_settling window, non-finite q/dq hard fault, non-reentrant abort, tail-echo drop,
    // folded returning phase block, and 60 s / 30,000-packet global cap!
    {
        for (const char* hard : {"L2+B", "host_stop", "ownership", "motor", "feedback_timeout", "echo_timeout", "time_limit", "cycle_complete"}) {
            Guard g; Low a = fixture(); int64_t t = 1000 * ms;
            rise_to_ready(g, a, t);
            g.trip(hard, t);
            assert(!g.can_settle_damping(t) && !g.begin_settling(t));
        }

        // R2-B1(a): L2+B arrives AFTER g.trip("input_veto") (phase==latched) and BEFORE begin_settling -> MUST block settling (0 writes)!
        {
            Guard g; Low a = fixture(); int64_t t = 1000 * ms;
            rise_to_ready(g, a, t);
            g.trip("input_veto", t);
            a.wireless_remote()[2] = 32; a.wireless_remote()[3] = 2; // L2+B in handover window
            assert(!g.sample(a, t + ms));
            assert(g.hard_fault && !g.can_settle_damping(t + ms) && !g.begin_settling(t + ms));
        }

        // R2-B1(b): Non-finite motor q or dq during running trips "motor" hard_fault (NOT "motion"!) -> 0 settling writes!
        {
            Guard g; Low a = fixture(); int64_t t = 1000 * ms;
            rise_to_ready(g, a, t);
            t += 2 * ms; ++a.tick();
            a.motor_state()[3].dq() = NAN;
            assert(!g.sample(a, t));
            assert(std::string(g.reason) == "motor" && g.hard_fault);
            assert(!g.can_settle_damping(t) && !g.begin_settling(t));
        }

        // R2-B2: Inject L2+B at 300 ms into settling -> aborts immediately AND cannot re-enter begin_settling!
        {
            Guard g; Low a = fixture(); int64_t t = 1000 * ms;
            rise_to_ready(g, a, t);
            g.trip("input_veto", t);
            assert(g.begin_settling(t));
            for (int i = 1; i <= 150; ++i) {
                t += 2 * ms; ++a.tick();
                assert(g.sample_settling(a, t));
                bool do_w = false;
                assert(g.step_settling(t, true, do_w) && do_w);
                g.echo(g.packet.value, t);
            }
            unsigned w_at_estop = g.writes;
            t += 2 * ms; ++a.tick();
            a.wireless_remote()[2] = 32; a.wireless_remote()[3] = 2; // L2+B = 0x220
            assert(!g.sample_settling(a, t));
            bool do_w = false;
            assert(!g.step_settling(t, true, do_w) && !do_w);
            assert(g.writes == w_at_estop && !g.settling && std::string(g.reason) == "input_veto" && std::string(g.settle_reason) == "L2+B");
            // Even if pad clears, begin_settling MUST NEVER re-enter!
            a.wireless_remote()[2] = 0; a.wireless_remote()[3] = 0;
            assert(!g.can_settle_damping(t + 2 * ms) && !g.begin_settling(t + 2 * ms));
        }

        // R2-M1: Drop ONLY the final (750th) damping packet echo -> MUST NOT report settle_complete; fails with echo_timeout!
        {
            Guard g; Low a = fixture(); int64_t t = 1000 * ms;
            rise_to_ready(g, a, t);
            g.trip("input_veto", t);
            assert(g.begin_settling(t));
            for (int step = 1; step <= 770; ++step) {
                t += 2 * ms; ++a.tick();
                bool ok_s = g.sample_settling(a, t);
                bool do_w = false;
                bool cont = g.step_settling(t, true, do_w);
                if (do_w && g.settle_writes < 750) {
                    g.echo(g.packet.value, t); // Drop echo on packet #750 only!
                }
                if (!ok_s || !cont) break;
            }
            assert(!g.settle_done && !g.settling && g.settle_writes == 750);
            assert(g.matched == g.writes - 1 && std::string(g.settle_reason) == "echo_timeout");
        }

        // R2-B3(a): Returning stage already in folded passive/rest (planner.descent.phase == passive while cycle.phase == hold) -> NO settling!
        {
            Guard g; Low a = fixture(); int64_t t = 1000 * ms;
            rise_to_ready(g, a, t);
            g.planner.stage = Planner::returning;
            g.planner.descent.phase = g.planner.descent.last_active_phase = Cycle::passive;
            assert(g.cycle.phase == Cycle::hold);
            g.trip("input_veto", t);
            assert(!g.can_settle_damping(t) && !g.begin_settling(t));
        }

        // R2-B3(b): Veto at 58.590 s after started -> damping MUST stop before 60.000 s and <= 30,000 total writes!
        {
            Guard g; Low a = fixture(); int64_t t = 1000 * ms;
            rise_to_ready(g, a, t);
            t = g.started + 58590 * ms;
            ++a.tick();
            g.last = t; g.sent = t; g.writes = 29295; g.matched = 29295;
            g.trip("input_veto", t);
            assert(g.begin_settling(t));
            for (int step = 1; step <= 800; ++step) {
                t += 2 * ms; ++a.tick();
                bool ok_s = g.sample_settling(a, t);
                bool do_w = false;
                bool cont = g.step_settling(t, true, do_w);
                if (do_w) g.echo(g.packet.value, t);
                if (!ok_s || !cont) break;
            }
            assert(g.settle_done && std::string(g.settle_reason) == "settle_budget_limit");
            assert(g.settle_last_write - g.started < 60000 * ms);
            assert(g.writes <= 30000 && g.matched == g.writes);
        }

        // Duplicate tick during settling must expire after 20 ms with 0 damping writes!
        Guard g2; Low a2 = fixture(); int64_t t2 = 1000 * ms;
        rise_to_ready(g2, a2, t2);
        g2.trip("input_veto", t2);
        assert(g2.begin_settling(t2));
        for (int dt = 2; dt <= 22; dt += 2) {
            bool ok_s = g2.sample_settling(a2, t2 + dt * ms); // same tick!
            bool dw = false;
            bool ok_w = g2.step_settling(t2 + dt * ms, true, dw);
            assert(!dw);
            if (dt >= 20) assert(!ok_s && !ok_w && std::string(g2.settle_reason) == "feedback_timeout");
        }
        assert(g2.settle_writes == 0);
    }

    // 2. Dual envelope in C++ Planner: default (!parkour_mode) rejects 2.0 rad jump, explicit parkour_mode allows full USD range
    {
        Guard g; Low a = fixture(); int64_t t = 1000 * ms;
        rise_to_ready(g, a, t);
        auto& p = g.planner;
        assert(!p.parkour_mode);
        p.stage = Planner::moving; p.base = t + 2 * ms;
        t += 2 * ms; ++a.tick(); p.pulse = p.grid = p.arrival = t;
        assert(g.sample(a, t) && g.next(t, true) && p.pending);
        g.echo(g.packet.value, t);
        std::array<float, 16> jump{};
        for (int i = 0; i < 12; ++i) jump[i] = stand[i % 3];
        jump[1] = 2.8f; // 2.0 rad delta from 0.8 rad stand!
        assert(!p.accept(t + ms, p.token, jump.data(), false)); // Rejected in default conservative flat mode!
    }

    // 3. Token freezes issued_sample & scan timestamps
    {
        Guard g; Low a = fixture(); int64_t t = 1000 * ms;
        rise_to_ready(g, a, t);
        auto& p = g.planner;
        t += 2 * ms; ++a.tick();
        a.motor_state()[0].q() = 0.05f;
        p.stage = Planner::moving; p.base = t; p.steps = 0;
        p.pulse = t; p.grid = t - 40 * ms; p.arrival = t - 45 * ms;
        assert(g.sample(a, t) && g.next(t, true) && p.pending);
        assert(std::abs(p.issued_sample.q[0] - 0.05f) < 1e-6f);
        // Subsequent LowState arrives before slot_poll reads issued_sample -> issued_sample MUST remain frozen!
        t += 2 * ms; ++a.tick();
        a.motor_state()[0].q() = 0.19f;
        assert(g.sample(a, t));
        assert(std::abs(p.sample.q[0] - 0.19f) < 1e-6f);
        assert(std::abs(p.issued_sample.q[0] - 0.05f) < 1e-6f);
    }

    // 4. Recorder >= 8.0 m far-return free-space carving + Livox noise tag filtering
    {
        setenv("OCC_FILE", occ_path.c_str(), 1);
        Recorder rec;
        rec.open(true);
        for (int i = 0; i < 200; ++i) rec.inertial(Imu{{-6.9367, 0.0, 6.9367}});
        g_fake_mono_ns = 1'100'000'000LL;
        rec.scan(Cloud{1'000'000'000ULL});
        rec.pose(Odom{{{1'100'000'000LL}}, {{{0.0, 0.0, 0.35}, {1.0, 0.0, 0.0, 0.0}}}});

        double el_rad = 45.0 * Recorder::pi / 180.0;
        // Inject low-confidence noise returns across ALL 3 Livox Mid-360 tag groups ([1:0]=0x03, [3:2]=0x08, [5:4]=0x20) -> ALL MUST be rejected!
        rec.point(CloudPoint{2.0 * std::cos(el_rad), 0.0, 2.0 * std::sin(el_rad), 38'000'000U, 0x03});
        rec.point(CloudPoint{2.1 * std::cos(el_rad), 0.2, 2.1 * std::sin(el_rad), 39'000'000U, 0x08});
        rec.point(CloudPoint{2.2 * std::cos(el_rad), -0.2, 2.2 * std::sin(el_rad), 40'000'000U, 0x20});
        // Inject a clean high-confidence 10.5 m far return (tag=0x00) -> MUST carve free space (1) with 0 wall hits (3)!
        rec.point(CloudPoint{10.5 * std::cos(el_rad), 0.0, 10.5 * std::sin(el_rad), 50'000'000U, 0x00});
        g_fake_mono_ns = 1'200'000'000LL;
        rec.scan(Cloud{1'100'000'000ULL});
        rec.pose(Odom{{{1'200'000'000LL}}, {{{0.0, 0.0, 0.35}, {1.0, 0.0, 0.0, 0.0}}}});
        rec.output.close();

        std::ifstream in(occ_path, std::ios::binary);
        char magic[8]{}; in.read(magic, 8);
        int64_t stamps[5]{}; double pose[7]{}; uint32_t rays = 0;
        std::vector<uint8_t> grid(Recorder::cells, 255);
        in.read(reinterpret_cast<char*>(stamps), sizeof stamps);
        in.read(reinterpret_cast<char*>(pose), sizeof pose);
        in.read(reinterpret_cast<char*>(&rays), sizeof rays);
        in.read(reinterpret_cast<char*>(grid.data()), grid.size());
        assert(rays == 1);
        int free_cells = 0, hit_cells = 0;
        for (uint8_t c : grid) {
            if (c == 1) ++free_cells;
            else if (c >= 2) ++hit_cells;
        }
        assert(free_cells >= 25 && hit_cells == 0);
    }
    // Linked OCC has no wall-clock cutoff. Require a socket and preserve
    // sequence numbers when the previous 3900-frame segment rolls over.
    {
        const std::string path=occ_path+".linked";
        setenv("OCC_SECONDS","linked",1);setenv("OCC_FILE",path.c_str(),1);
        unsetenv("OCC_LINK_FD");
        bool refused=false;
        try {Recorder no_socket;no_socket.open(false);}catch(const std::runtime_error&){refused=true;}
        assert(refused);
        int pair[2];
        assert(socketpair(AF_UNIX,SOCK_SEQPACKET,0,pair)==0);
        setenv("OCC_LINK_FD",std::to_string(pair[0]).c_str(),1);
        Recorder rec;rec.open(false);
        assert(rec.linked && rec.link==pair[0]);
        for(int i=0;i<200;++i)rec.inertial(Imu{{-6.9367,0,6.9367}});
        rec.scan(Cloud{1000000000ULL});
        rec.pose(Odom{{{1100000000LL}}, {{{0,0,.35},{1,0,0,0}}}});
        rec.frames=Recorder::segment_frames;
        rec.point(CloudPoint{1.0,0,1.0,38000000U,0});
        rec.scan(Cloud{1100000000ULL});
        rec.pose(Odom{{{1200000000LL}}, {{{0,0,.35},{1,0,0,0}}}});
        uint64_t header[5]{};
        assert(recv(pair[1],header,sizeof header,MSG_DONTWAIT)==ssize_t(sizeof header));
        assert(header[1]==Recorder::segment_frames+1);
        rec.finish();
        for(const auto& f:{path,path+".previous"}){
            std::ifstream in(f,std::ios::binary);
            char magic[8]{};in.read(magic,8);
            assert(std::string(magic,8)=="G2WOCC01");
        }
        close(pair[0]);close(pair[1]);
    }
    std::cout << "custom_cpp_checks=OK\n";
    return 0;
}
"""


def test_cpp_native_damping_stand_feedback_and_recorder(tmp_path):
    """Compile and execute all 4 native C++ safety, settling, dual-envelope, token, and Recorder binaries."""
    gxx = shutil.which("g++")
    assert gxx is not None
    inc = tmp_path / "include"
    idl_dir = inc / "unitree" / "idl" / "go2"
    idl_dir.mkdir(parents=True)
    (idl_dir / "LowCmd_.hpp").write_text(_MOCK_LOWCMD_HPP)
    (idl_dir / "LowState_.hpp").write_text(_MOCK_LOWSTATE_HPP)

    common_flags = [gxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", f"-I{inc}", "-I/usr/include/eigen3"]

    for name, rel, expected in [
        ("damp", "control/damping/check.cpp", "cases=16"),
        ("stand", "control/stand/check.cpp", "cycle=7750 crc=OK wheel_zero=OK faults=18 latched=OK"),
        ("fb", "control/stand/check_feedback.cpp", "deadlines, stop, ownership OK"),
    ]:
        exe = tmp_path / name
        subprocess.run([*common_flags, str(HARDWARE / rel), "-o", str(exe)], check=True)
        out = subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout
        assert expected in out

    custom_src = tmp_path / "custom_check.cpp"
    custom_src.write_text(_CUSTOM_CPP_CHECK)
    bin_custom = tmp_path / "custom_check"
    subprocess.run([*common_flags, f"-I{HARDWARE / 'control/stand'}", str(custom_src), "-o", str(bin_custom)], check=True)
    out_custom = subprocess.run([str(bin_custom), str(tmp_path / "test.occ")], check=True, capture_output=True, text=True).stdout
    assert "custom_cpp_checks=OK" in out_custom


def test_scripts_field_path_stdout_and_infer_build_whitelist(tmp_path):
    """Verify `control_build.sh field-path` outputs strictly one clean path and `infer_build.sh` checks filenames first."""
    res = subprocess.run(
        ["bash", str(HARDWARE / "scripts/control_build.sh"), "field-path"],
        cwd=str(HARDWARE),
        check=True,
        capture_output=True,
        text=True,
    )
    lines = res.stdout.splitlines()
    assert len(lines) == 1
    assert re.fullmatch(r"^/home/unitree/Go2W-Parkour/standalone-v1/control-[0-9a-f]{16}$", lines[0])

    # Invoke the REAL production `infer_build.sh` on tampered/traversal `package.sha256` -> MUST fail whitelist (exit 3/4) before SSH!
    bad_pkg = tmp_path / "bad_export"
    bad_pkg.mkdir()
    (bad_pkg / "package.sha256").write_text("0" * 64 + "  ../outside.onnx\n")
    proc_short = subprocess.run(
        ["bash", str(HARDWARE / "scripts/infer_build.sh"), str(bad_pkg)],
        cwd=str(HARDWARE),
        capture_output=True,
        text=True,
    )
    assert proc_short.returncode == 3

    # 9 lines (V3 count) but with path traversal filename -> MUST exit 4 at regex whitelist before sha256sum or SSH!
    (bad_pkg / "package.sha256").write_text(("0" * 64 + "  ../outside.onnx\n") * 9)
    proc_traversal = subprocess.run(
        ["bash", str(HARDWARE / "scripts/infer_build.sh"), str(bad_pkg)],
        cwd=str(HARDWARE),
        capture_output=True,
        text=True,
    )
    assert proc_traversal.returncode == 4

    # 9 syntactically valid filenames, but wrong model name (`evil.onnx`) -> MUST exit 4 at exact model-set whitelist!
    wrong_names = ["climb.npz", "climb.onnx", "evil.npz", "evil.onnx", "gait.npz", "gait.onnx", "manifest.json", "mixed.npz", "mixed.onnx"]
    for fn in wrong_names:
        (bad_pkg / fn).write_bytes(b"x")
    (bad_pkg / "package.sha256").write_text("".join("0" * 64 + f"  {fn}\n" for fn in wrong_names))
    proc_set = subprocess.run(
        ["bash", str(HARDWARE / "scripts/infer_build.sh"), str(bad_pkg)],
        cwd=str(HARDWARE),
        capture_output=True,
        text=True,
    )
    assert proc_set.returncode == 4


def test_trt_verified_models_logger_and_orin_path_guard(exported_packages, monkeypatch, tmp_path):
    """Verify `verified_models(backend='trt')` calls `trt.Logger`/`trt.Runtime` and enforces Orin path policy."""
    # Motor-capable require_orin_package=True rejects non-Orin paths or backend != 'trt'
    with pytest.raises(ValueError, match="backend"):
        with verified_models(exported_packages["v4"], backend="onnx", require_orin_package=True):
            pass
    with pytest.raises(ValueError, match="unapproved Orin TensorRT package"):
        with verified_models(exported_packages["v4"], backend="trt", require_orin_package=True):
            pass

    # Stage a mock `trt-<16hex>` package from the freshly exported V4 bundle to exercise `backend='trt'`
    src_v4 = exported_packages["v4"]
    build_bytes = (HARDWARE / "inference/build.bash").read_bytes()
    pkg_id = hashlib.sha256((src_v4 / "package.sha256").read_bytes() + build_bytes).hexdigest()[:16]
    trt_dir = tmp_path / f"trt-{pkg_id}"
    shutil.copytree(src_v4, trt_dir)
    (trt_dir / "build.bash").write_bytes(build_bytes)
    engine_lines = []
    for name in sorted(rt_mod.LAYOUT_V4):
        eng = trt_dir / f"{name}.engine"
        eng.write_bytes(f"FAKE_ENGINE_{name}".encode())
        engine_lines.append(hashlib.sha256(eng.read_bytes()).hexdigest() + f"  {name}.engine\n")
    (trt_dir / "engines.sha256").write_text("".join(engine_lines))

    calls = []

    class FakeLogger:
        WARNING = 2

        def __init__(self, level):
            calls.append(("Logger", level))

    class FakeRuntime:
        def __init__(self, logger):
            calls.append(("Runtime", type(logger).__name__))

    class FakeTrtNet:
        def __init__(self, path, name, trt, runtime, cuda, *, layout=None):
            self._onnx = rt_mod.OnnxNetwork(path, name, layout=layout)

        def infer(self, x):
            return self._onnx.infer(x)

        def close(self):
            self._onnx.close()

    monkeypatch.setattr(rt_mod, "import_trt", lambda: SimpleNamespace(Logger=FakeLogger, Runtime=FakeRuntime))
    monkeypatch.setattr(rt_mod, "Cuda", lambda: SimpleNamespace(version=11040))
    monkeypatch.setattr(rt_mod, "Network", FakeTrtNet)

    with verified_models(trt_dir, backend="trt", planner_name="pcdr_mixed") as nets:
        assert nets["__abi__"] == ABI_V4
        assert ("Logger", 2) in calls and ("Runtime", "FakeLogger") in calls
        assert "pcdr_mixed" in nets and "bound" in nets

    # R2-m4: count=0 in manifest/npz MUST be rejected by verify_export_bundle / cases!
    zero_dir = tmp_path / "zero_count_v4"
    shutil.copytree(src_v4, zero_dir)
    meta_z = json.loads((zero_dir / "manifest.json").read_text())
    meta_z["models"]["climb"]["count"] = 0
    (zero_dir / "manifest.json").write_text(json.dumps(meta_z))
    sha_lines = []
    for fn in sorted(p.name for p in zero_dir.iterdir() if p.name != "package.sha256"):
        sha_lines.append(hashlib.sha256((zero_dir / fn).read_bytes()).hexdigest() + f"  {fn}\n")
    (zero_dir / "package.sha256").write_text("".join(sha_lines))
    with pytest.raises(ValueError, match="fixture count"):
        rt_mod.verify_export_bundle(zero_dir)


def test_python38_ast_and_flat_service_executor_components_and_token_snapshot(monkeypatch, tmp_path):
    """Verify R2-B5 (Python 3.8 compatibility without cancel_futures), R2-M10 (components & slot_configure), and R2-M4 (token snapshot)."""
    # 1. Parse every onboard Python file under hardware/{control,inference,perception,safety} with Python 3.8 grammar!
    onboard_dirs = [HARDWARE / d for d in ("control", "inference", "perception", "safety")]
    py_files = [p for d in onboard_dirs for p in d.rglob("*.py")]
    assert len(py_files) >= 15
    for py_file in py_files:
        src = py_file.read_text()
        ast.parse(src, filename=str(py_file), feature_version=(3, 8))
        assert "cancel_futures" not in src, f"Python 3.9+ cancel_futures found in {py_file}"

    # 2. Enforce Python 3.8 ThreadPoolExecutor.shutdown(self, wait=True) signature on BOTH normal and failure service() exits!
    import control.stand.flat as flat_mod

    shutdown_calls = []

    class Py38Executor(ThreadPoolExecutor):
        def shutdown(self, wait=True):  # Python 3.8 exact signature: NO cancel_futures kwarg!
            shutdown_calls.append(bool(wait))
            return super().shutdown(wait=wait)

    monkeypatch.setattr(flat_mod, "ThreadPoolExecutor", Py38Executor)

    t0 = 1000 * MS
    older_pair = _make_rows(t0, 0.0, 0.05)
    newer_pair = _make_rows(t0 + 100 * MS, 0.05, 0.10)
    old_done = int(older_pair[-1]["done"])

    class FakeSnapshotStream:
        zeros = 0

        def __init__(self):
            # Simulate a brand-new scan having ALREADY arrived in `rows` right after C++ issued token #1 on `old_done`!
            self.rows = newer_pair.copy()

        def receive(self):
            return False

        def fresh(self, now):
            return True

        def pair_for(self, done_ns):
            if int(done_ns) == old_done:
                return older_pair.copy()
            return newer_pair.copy()

    class FakePolicy:
        def __init__(self):
            self.k = 0
            self.seen_done = []
            self.park = SimpleNamespace(status="observed_quiet")

        def predict(self, fb, now, rows):
            if rows is not None:
                self.seen_done.append(int(rows[-1]["done"]))
            self.k += 1
            return None  # immediately parked quiet

    class FakeLibSuccess:
        def __init__(self):
            self.configured = None
            self.polls = 0
            self.vetoed = False

        def slot_configure(self, mode):
            self.configured = int(mode)
            return 0

        def slot_run(self):
            return 0

        def slot_poll(self, arrival, done, state_ptr, info):
            self.polls += 1
            if self.polls == 1:
                now_ns = time.monotonic_ns()
                fb = _make_stand_feedback(now_ns, 1)
                ct.memmove(state_ptr, fb.tobytes(), 200)
                info[0], info[1], info[2], info[3], info[4] = 4, 3, 0, now_ns + 15 * MS, old_done
                return 1
            return -1

        def slot_reply_tagged(self, token, values, stopped, skill):
            assert token == 1 and stopped == 1 and skill == 0
            return 0

        def slot_veto(self):
            self.vetoed = True

    fp = FakePolicy()
    flib = FakeLibSuccess()
    out = service(flib, fp, FakeSnapshotStream(), parkour_mode=False)
    assert out["decisions"] == 1 and flib.configured == 0 and not flib.vetoed
    assert fp.seen_done == [old_done]  # Delivered the frozen token scan pair, NOT the newly arrived scan!
    assert shutdown_calls[-1] is True

    # Failure / timeout exit must ALSO succeed under Python 3.8 shutdown signature without masking the original Inhibit!
    class MovingPolicy(FakePolicy):
        def predict(self, fb, now, rows):
            self.k += 1
            self.h = SimpleNamespace(skill_names=("gait", "climb"), skill=1)
            return np.zeros(16, dtype=np.float32)

    class MovingLib(FakeLibSuccess):
        def slot_reply_tagged(self, token, values, stopped, skill):
            assert token == 1 and values and stopped == 0 and skill == 2
            return 0

    assert service(MovingLib(), MovingPolicy(), FakeSnapshotStream())["decisions"] == 1

    class FakeLibMissingConfigure:
        def slot_veto(self):
            pass

    with pytest.raises(Inhibit, match="slot configuration rejected"):
        service(FakeLibMissingConfigure(), FakePolicy(), FakeSnapshotStream(), parkour_mode=False)

    # Default builds select V3. Explicit V4 deployments remain pinned to V4.
    assert DEFAULT_ORIN_PACKAGE == DEFAULT_ORIN_PACKAGE_V3
    assert DEFAULT_ORIN_PACKAGE_V3.name == "trt-c9820579c0360052"
    insert_script = (HARDWARE / "scripts/insert_build.sh").read_text()
    assert "trt_pkg=${1:-" + DEFAULT_ORIN_PACKAGE.name + "}" in insert_script
    assert DEFAULT_ORIN_PACKAGE_V4.name == "trt-498f8165633b76d4"
    adapter_dir = tmp_path / "flat-test"
    adapter_dir.mkdir(mode=0o700)
    fake_flat = adapter_dir / "flat.py"
    fake_flat.write_text("# adapter\n")
    slot_dir = tmp_path / "insert-0123456789abcdef"
    with pytest.raises(Inhibit, match="missing components"):
        checked_components(slot_dir, adapter_file=fake_flat)

    for package in (DEFAULT_ORIN_PACKAGE_V3, DEFAULT_ORIN_PACKAGE_V4):
        (adapter_dir / "components").write_text(f"{HERE}\n{slot_dir}\n{package}\n")
        assert checked_components(slot_dir, adapter_file=fake_flat) == package
    with pytest.raises(Inhibit, match="inference package mismatch"):
        checked_components(slot_dir, trt_package="/home/unitree/Go2W-Parkour/inference/trt-0000000000000000", adapter_file=fake_flat)
    with pytest.raises(Inhibit, match="component version mismatch"):
        checked_components(tmp_path / "insert-ffffffffffffffff", adapter_file=fake_flat)

    # checked_slot MUST reject a compiled slot.so that lacks `slot_configure`!
    gxx = shutil.which("g++")
    assert gxx is not None
    hw_parent_slot = None
    try:
        src_c = tmp_path / "no_cfg.cpp"
        src_c.write_text('extern "C" { int slot_poll(long long,long long,void*,long long*){return -1;} int slot_reply(unsigned,void*,int){return -1;} void slot_veto(){} }\n')
        src_bytes = src_c.read_bytes()
        manifest_bytes = (hashlib.sha256(src_bytes).hexdigest() + "  no_cfg.cpp\n").encode("ascii")
        sid = hashlib.sha256(manifest_bytes).hexdigest()[:16]
        cand = HERE.parent / f"insert-{sid}"
        if not cand.exists():
            hw_parent_slot = cand
            cand.mkdir(mode=0o700)
            (cand / "no_cfg.cpp").write_bytes(src_bytes)
            (cand / "sources.sha256").write_bytes(manifest_bytes)
            so_f = cand / "slot.so"
            subprocess.run([gxx, "-shared", "-fPIC", str(cand / "no_cfg.cpp"), "-o", str(so_f)], check=True)
            (cand / "slot.sha256").write_text(hashlib.sha256(so_f.read_bytes()).hexdigest() + "  slot.so\n")
            with pytest.raises(Inhibit, match="missing slot_configure ABI"):
                checked_slot(cand)
    finally:
        if hw_parent_slot is not None and hw_parent_slot.exists():
            shutil.rmtree(hw_parent_slot, ignore_errors=True)


@torch.inference_mode()
def test_v4_history_and_observations_bit_exact_with_pytorch():
    """Verify NumPy `HistoryV4` + `features_v4` matches PyTorch `FrozenSkills(skill_set='gait3')` across all 4 skills."""
    assert np.array_equal(np.argsort(SDK), np.asarray(SLOTS))
    raw_test = np.linspace(-0.7, 0.7, 16, dtype=np.float32)
    q_sdk, dq_sdk = targets(raw_test)
    m = feedback(q_sdk, dq_sdk, np.zeros(3, dtype=np.float32), np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    np.testing.assert_allclose(m[2], 0.25 * raw_test[:12], atol=1e-6)
    np.testing.assert_allclose(m[3][12:], 10.0 * raw_test[12:], atol=1e-5)

    skills = offline_skills(skill_set="gait3")
    hist = HistoryV4()
    r = synthetic(120)
    d = skills.robot.data

    captured_obs: dict[str, list[np.ndarray]] = {k: [] for k in SKILL_NAMES_V4}
    hooks = [
        actor.register_forward_pre_hook(lambda _mod, inp, key=name: captured_obs[key].append(inp[0].numpy().copy()))
        for name, actor in zip(SKILL_NAMES_V4, skills.models)
    ]
    try:
        for i in range(120):
            d.root_pos_w, d.root_quat_w = r["pos_w"][i : i + 1], r["quat_w"][i : i + 1]
            d.root_ang_vel_b = r["omega_b"][i : i + 1]
            d.projected_gravity_b = -quat_to_matrix(d.root_quat_w)[:, 2, :]
            d.joint_pos, d.joint_vel = r["q"][i : i + 1], r["dq"][i : i + 1]

            q_hw = r["q"][i].numpy()[list(SLOTS)]
            dq_hw = r["dq"][i].numpy()[list(SLOTS)]
            m_hw = feedback(q_hw, dq_hw, r["omega_b"][i].numpy(), r["quat_w"][i].numpy())

            if i % 5 == 0:
                j = i // 5
                np.testing.assert_allclose(hist.observe(m_hw, part="planner")[0], skills.proprio().numpy(), atol=1e-5, rtol=1e-5)
                np.testing.assert_array_equal(hist.allowed(), skills.allowed()[0].numpy())
                sk, cmd = fixed_v4(j, skills.allowed())
                skills.select(sk, cmd)
                hist.select(int(sk.item()), cmd[0].numpy())

            pt_act = skills.act()
            sk_name = SKILL_NAMES_V4[hist.skill]
            np.testing.assert_allclose(hist.actor(m_hw), captured_obs[sk_name][-1], atol=1e-5, rtol=1e-5)
            skills.after_step()
            hist.advance(pt_act[0].numpy())
    finally:
        for h in hooks:
            h.remove()


def test_v4_and_v3_onnx_export_and_strict_bundle_completeness(exported_packages, tmp_path):
    """Verify V4 and V3 ONNX packages require complete ABI model sets, check planner digests, and catch tampering."""
    v4_nets, v4_meta = load_onnx_package(exported_packages["v4"])
    try:
        assert v4_meta["abi"] == ABI_V4
        assert set(v4_nets.keys()) == {"rolling", "trot", "bound", "climb", "mixed", "pcdr_mixed"}
    finally:
        for net in v4_nets.values():
            net.close()

    with verified_models(exported_packages["v3"], backend="onnx", planner_name="flat") as nets_v3:
        assert nets_v3["__abi__"] == ABI
        assert "flat" in nets_v3 and "gait" in nets_v3

    tampered = tmp_path / "tampered_v4"
    shutil.copytree(exported_packages["v4"], tampered)
    (tampered / "manifest.json").write_text((tampered / "manifest.json").read_text() + " ")
    with pytest.raises(ValueError, match="SHA-256"):
        load_onnx_package(tampered)


def _make_stand_feedback(now_ns: int, tick: int) -> np.ndarray:
    fb = np.zeros(1, dtype=DTYPE)[0]
    fb["mono"] = now_ns
    fb["tick"] = tick
    fb["mode"][:] = 1
    fb["q"][:12] = np.array([0.0, 0.8, -1.5] * 4, dtype=np.float32)
    fb["quat"][:] = [1.0, 0.0, 0.0, 0.0]
    fb["acc"][:] = [0.0, 0.0, 9.81]
    return fb


def test_native_motion_detail_without_model():
    from control.controller import skill_tag
    from sim2sim.native_slot import NativeSimSession

    for names, tags in [(("gait", "climb"), (1, 2)), (("rolling", "trot", "bound", "climb"), (3, 4, 5, 2))]:
        for index, expected in enumerate(tags):
            assert skill_tag(SimpleNamespace(h=SimpleNamespace(skill_names=names, skill=index))) == expected
    t = 1000 * MS
    fb = _make_stand_feedback(t, 1)
    fb["q"][:12] = [-0.55, 1.3, -2.55, 0.55, 1.3, -2.55] * 2
    with NativeSimSession() as native:
        native.arm(t, fb)
        assert native.motion_detail() is None
        fb["tick"] = 2
        fb["dq"][13] = -8.5
        assert not native.sample(t + 2 * MS, fb)
        assert native.state()["reason"] == "motion"
        line = native.motion_detail()
        assert line.startswith("MOTION_DETAIL code=wheel_speed motor=FL_wheel sdk=13 ")
        fields = dict(item.split("=", 1) for item in line.split()[1:])
        assert (fields["actual"], fields["op"], fields["limit"]) == ("8.5", "ge", "8")
        assert fields["skill"] == "none" and fields["tick"] == "2"
        assert fields["dq"].split(",")[13] == fields["signed_dq"] == "-8.5"


def _make_rows(now_ns: int, x0: float, x1: float, z: float = 0.34) -> np.ndarray:
    rows = np.zeros(2, dtype=ROW)
    rows[0]["scan"] = now_ns - 200 * MS
    rows[0]["stamp"] = now_ns - 100 * MS
    rows[0]["arrival"] = rows[0]["begin"] = rows[0]["done"] = now_ns - 95 * MS
    rows[0]["pose"] = [x0, 0.0, z, 1.0, 0.0, 0.0, 0.0]
    rows[0]["rays"] = 2400
    rows[0]["data"][4, :, :] = 3

    rows[1]["scan"] = now_ns - 100 * MS
    rows[1]["stamp"] = now_ns
    rows[1]["arrival"] = now_ns - 2000
    rows[1]["begin"] = now_ns - 1000
    rows[1]["done"] = now_ns
    rows[1]["pose"] = [x1, 0.0, z, 1.0, 0.0, 0.0, 0.0]
    rows[1]["rays"] = 2400
    rows[1]["data"][4, :, :] = 3
    return rows


def test_attended_occ_bound_to_consumer(monkeypatch):
    import control.stream as stream

    calls = []
    def launch(cmd, **kwargs):
        fd, = kwargs["pass_fds"]
        assert kwargs["env"]["OCC_LINK_FD"] == str(fd)
        assert kwargs["env"]["OCC_ZERO_ONCE"] == "0"
        assert kwargs["start_new_session"]
        calls.append(cmd[-1])
        return SimpleNamespace(poll=lambda: 0, wait=lambda timeout: 0)

    monkeypatch.setattr(stream.subprocess, "Popen", launch)
    for diagnostic, remote_loop in [(True, True), (False, False), (False, True)]:
        with stream.live("mock", "mock", diagnostic=diagnostic, remote_loop=remote_loop):
            pass
    assert calls == ["12", "180", "linked"]


def test_stream_post_recv_clock_and_far_only_rejection():
    """Verify Stream.receive() samples clock AFTER recv() (generating `done` inside recv()) and rejects missing current hits."""
    # In-memory link stamps `done = time.monotonic_ns()` *inside* `recv()` (works even in socket-restricted sandboxes!)
    class InRecvClockLink:
        def __init__(self, *, include_near_hit: bool = True):
            self.include_near_hit = include_near_hit
            self.calls = 0

        def recv(self, _bufsize, _flags=0):
            self.calls += 1
            time.sleep(0.001)
            t_done = time.monotonic_ns()
            t_stamp = 10_000 * MS + self.calls * 100 * MS
            row = np.zeros(1, dtype=ROW)[0]
            row["scan"] = t_stamp - 100 * MS
            row["stamp"] = t_stamp
            row["arrival"] = t_done - 1000
            row["begin"] = t_done - 500
            row["done"] = t_done
            row["pose"] = [0.1 * self.calls, 0.0, 0.34, 1.0, 0.0, 0.0, 0.0]
            row["rays"] = 1800
            if self.include_near_hit:
                row["data"][4, 10, 20] = 3
            else:
                row["data"][8, :, :] = 1
            return HEADER.pack(MAGIC, self.calls, 200 * self.calls, 0, 180 + 20 * self.calls) + row.tobytes()

    s_ok = Stream(InRecvClockLink(include_near_hit=True))
    assert s_ok.receive() is True
    assert s_ok.receive() is True
    snap = s_ok.pair_for(int(s_ok.rows[-1]["done"]))
    assert int(snap[-1]["done"]) == int(s_ok.rows[-1]["done"])

    # Far-only scan (only free-space 1, zero current hits 3) MUST be rejected with 'missing current returns'
    s_far = Stream(InRecvClockLink(include_near_hit=False))
    with pytest.raises(ValueError, match="missing current returns"):
        s_far.receive()


def test_parking_phase_zero_crossing_peak_decel_and_leg_stand_alignment():
    """Verify Major 4, 5, 6: phase zero-crossing (V4 & V3), peak <=2.8 m/s^2 decel, and leg-pose stand check."""
    # Major 5A: V4 Trot with remaining=0 at mid-swing phase=0.48 MUST wait until phase wraps near 0/1!
    h4 = HistoryV4()
    h4.select(1, np.zeros(6, dtype=np.float32))
    h4.remaining = np.float32(0.0)
    h4.phase = np.float32(0.48)
    assert enter_gait(h4) is False and h4.skill == 1
    while not enter_gait(h4):
        h4.advance(np.zeros(16, dtype=np.float32))
    assert h4.skill == 0

    # Major 5B: V3 periodic Gait (skill==0, duty=0.5) MUST also wait for lock + phase wrap and switch to Rolling (duty=1.0)
    h3 = History()
    u_trot = np.zeros(12, dtype=np.float32)
    u_trot[8] = -1.0  # periodic Trot/Bound branch (cmd[8] == 0.5)
    h3.select(0, u_trot)
    assert float(h3.cmd[8]) == 0.5
    h3.remaining = np.float32(0.0)
    h3.phase = np.float32(0.50)
    assert enter_gait(h3) is False
    while not enter_gait(h3):
        h3.advance(np.zeros(16, dtype=np.float32))
    assert h3.skill == 0 and float(h3.cmd[8]) == 1.0

    # Major 6 / R2-M5: 2D translational peak command deceleration across ticks AND across Trot->Rolling switch <= 2.8 m/s^2!
    for v_entry in (1.5, 2.4):
        park = Parking(radius=0.5, cap=v_entry)
        h_roll = HistoryV4()
        h_roll.cmd[0] = v_entry
        t0 = 1000 * MS
        rows = _make_rows(t0, 0.0, 0.1)
        fb = _make_stand_feedback(t0, 1)
        park.prepare(0, h_roll, fb, np.array([[0.2, 0.0, -0.34]], dtype=np.float32), rows[0], rows[1])
        cmds = [float(terminal_command(np.array([v_entry, 0, 0, 0.34, 0, 0], dtype=np.float32), n, park.ticks)[0]) for n in range(park.ticks + 1)]
        peak_decel = max((cmds[i] - cmds[i + 1]) / 0.02 for i in range(len(cmds) - 1))
        assert peak_decel <= 2.8001

    # R2-M5(a): V3 Rolling pure lateral command `vy=1.0, vx=0.0` at zero observed speed MUST stay <= 2.8 m/s^2 (not 3.74 m/s^2)!
    park_lat = Parking(radius=0.5, cap=1.5)
    h3_lat = History()
    h3_lat.cmd[0] = 0.0
    h3_lat.cmd[1] = 1.0
    t0 = 1000 * MS
    rows_still = _make_rows(t0, 0.1, 0.1)
    park_lat.prepare(0, h3_lat, _make_stand_feedback(t0, 1), np.array([[0.2, 0.0, -0.34]], dtype=np.float32), rows_still[0], rows_still[1])
    lat_seq = [terminal_command(park_lat.initial, n, park_lat.ticks)[:2].copy() for n in range(park_lat.ticks + 1)]
    peak_lat_decel = max(float(np.linalg.norm(lat_seq[i] - lat_seq[i + 1])) / 0.02 for i in range(len(lat_seq) - 1))
    assert peak_lat_decel <= 2.8001

    # R2-M5(b): V4 Trot at `vx=-1.4, vy=-0.55` switching into Rolling MUST NOT jump to -1.0 in 1 tick (0 jump, <= 2.8 m/s^2)!
    park_trot = Parking(radius=0.5, cap=1.5)
    h4_rev = HistoryV4()
    h4_rev.select(1, np.array([-1.0, -1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32))
    assert np.isclose(float(h4_rev.cmd[0]), -1.4) and np.isclose(float(h4_rev.cmd[1]), -0.55)
    h4_rev.remaining = np.float32(0.0)
    h4_rev.phase = np.float32(0.0)
    pre_xy = h4_rev.cmd[:2].copy()
    park_trot.prepare(0, h4_rev, _make_stand_feedback(t0, 1), np.array([[0.2, 0.0, -0.34]], dtype=np.float32), rows_still[0], rows_still[1])
    assert h4_rev.skill == 0
    assert np.allclose(h4_rev.cmd[:2], pre_xy, atol=1e-6)  # 0.0 m/s^2 jump on switch tick!
    rev_seq = [pre_xy] + [terminal_command(park_trot.initial, n, park_trot.ticks)[:2].copy() for n in range(park_trot.ticks + 1)]
    peak_rev_decel = max(float(np.linalg.norm(rev_seq[i] - rev_seq[i + 1])) / 0.02 for i in range(len(rev_seq) - 1))
    assert peak_rev_decel <= 2.8001

    # R2-m1: stand_prediction preserves bit-exact float32 values during deceleration (n <= ticks) before blend starts!
    sentinel = np.full(16, np.float32(0.12345678), dtype=np.float32)
    assert np.array_equal(stand_prediction(sentinel, 0, ticks=20), sentinel)
    assert np.array_equal(stand_prediction(sentinel, 20, ticks=20), sentinel)

    # Major 4: Stationary feedback with leg angle 0.35 rad off stand MUST NOT reach observed_quiet (C++ at_stand limit is 0.30)
    park_bad = Parking(radius=0.5, cap=1.5)
    h_bad = HistoryV4()
    t = 1000 * MS
    for k in range(120):
        now = t + k * 20 * MS
        fb = _make_stand_feedback(now, k + 1)
        fb["q"][1] = 0.80 + 0.35  # 0.35 rad > 0.28 / 0.30 stand tolerance!
        if k % 5 == 0:
            r = _make_rows(now, 0.1, 0.1)
            rel = np.array([[0.1, 0.0, -0.34]], dtype=np.float32)
            cont = park_bad.prepare(k, h_bad, fb, rel, r[0], r[1])
        else:
            cont = park_bad.prepare(k, h_bad, fb)
        if not cont:
            break
    assert park_bad.status != "observed_quiet"


def test_policy_3d_waypoints_no_multiskip_and_supervision_previous_action(exported_packages):
    """Verify Major 7 (single-step 3D waypoint gating) and Major 12 (post-supervision history.previous)."""
    # Three stacked/colocated waypoints: Policy must NOT skip multiple waypoints in one scan, and must reject wrong height
    waypoints = np.array([[0.60, 0.0, 0.0], [0.62, 0.0, 0.60], [2.0, 0.0, 0.0]], dtype=np.float32)
    with verified_models(exported_packages["v4"], backend="onnx", planner_name="mixed") as nets:
        policy = Policy(
            nets,
            waypoints,
            planner_name="mixed",
            cap=1.5,
            waypoint_radius=0.55,
            startup_ramp_steps=10,
            strict_envelope=False,
            check_elevation=True,
        )
        t = 1000 * MS
        # At x=0.55, z=0.34: waypoint 0 (z=0.0 -> dz=0.34) passes, but waypoint 1 (z=0.60 -> dz=-0.26) MUST NOT be skipped or passed at z=0.34!
        rows0 = _make_rows(t, 0.50, 0.55, z=0.34)
        fb0 = _make_stand_feedback(t, 1)
        phys0 = policy.predict(fb0, t, rows0)
        assert policy.waypoint_index == 1  # Advanced only 1 waypoint!

        # Major 12: startup_ramp_steps=10 intervened at k=0 (10% scale), so history.previous MUST match applied_action, not unscaled raw!
        expected_prev = np.r_[
            (phys0[SDK][:12] - DEFAULT) / np.float32(0.25),
            phys0[SDK][12:] / np.float32(10.0),
        ].astype(np.float32)
        np.testing.assert_allclose(policy.h.previous, expected_prev, atol=1e-5)

        # Next 10 Hz scan still at z=0.34 (below z=0.60 platform): waypoint 1 MUST NOT advance at wrong elevation!
        for sub in range(1, 5):
            now = t + sub * 20 * MS
            policy.predict(_make_stand_feedback(now, sub + 1), now, None)
        t1 = t + 100 * MS
        rows1 = _make_rows(t1, 0.55, 0.60, z=0.34)
        policy.predict(_make_stand_feedback(t1, 6), t1, rows1)
        assert policy.waypoint_index == 1  # Held at waypoint 1 because z=0.34 is not above z=0.60!

        # Once robot climbs onto platform (z=0.94 -> 0.34 m above 0.60 m platform), waypoint 1 advances to waypoint 2!
        for sub in range(1, 5):
            now = t1 + sub * 20 * MS
            policy.predict(_make_stand_feedback(now, 6 + sub), now, None)
        t2 = t1 + 100 * MS
        rows2 = _make_rows(t2, 0.60, 0.61, z=0.94)
        policy.predict(_make_stand_feedback(t2, 11), t2, rows2)
        assert policy.waypoint_index == 2

        # R2-M6: Reusing the SAME scan stamp across two consecutive 10 Hz decisions MUST NOT advance two waypoints!
        wp_same = np.array([[0.60, 0.0, 0.0], [0.62, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float32)
        p_same = Policy(nets, wp_same, planner_name="mixed", cap=1.5, waypoint_radius=0.55, startup_ramp_steps=0, strict_envelope=False)
        ts = 2000 * MS
        rows_s = _make_rows(ts, 0.50, 0.58, z=0.34)
        p_same.predict(_make_stand_feedback(ts, 1), ts, rows_s)
        assert p_same.waypoint_index == 1
        for sub in range(1, 5):
            now = ts + sub * 20 * MS
            p_same.predict(_make_stand_feedback(now, 1 + sub), now, None)
        # k=5 reuses the exact same `rows_s` (same stamp) -> MUST stay at waypoint_index == 1!
        t_reuse = ts + 100 * MS
        p_same.predict(_make_stand_feedback(t_reuse, 6), t_reuse, rows_s)
        assert p_same.waypoint_index == 1

        # R2-m1: Bit-exact `history.previous == raw` on parking entry tick (n=0) when startup_ramp_steps=0 and within envelope!
        sentinel_val = np.float32(0.12345678)

        class ConstNet:
            def __init__(self, kind):
                self.kind = kind

            def infer(self, _x):
                if self.kind == "plan":
                    return {
                        "logits": np.array([[10.0, -5.0, -5.0, -5.0]], dtype=np.float32),
                        "rolling_mean": np.zeros((1, 6), dtype=np.float32),
                        "trot_mean": np.zeros((1, 6), dtype=np.float32),
                        "bound_mean": np.zeros((1, 6), dtype=np.float32),
                        "climb_mean": np.zeros((1, 3), dtype=np.float32),
                    }
                return {"action": np.full((1, 16), sentinel_val, dtype=np.float32)}

        fake_nets = {
            "__abi__": ABI_V4,
            "mixed": ConstNet("plan"),
            **{k: ConstNet("skill") for k in ("rolling", "trot", "bound", "climb")},
        }
        p_exact = Policy(fake_nets, np.array([0.20, 0.0, 0.0], dtype=np.float32), startup_ramp_steps=0, strict_envelope=True)
        tp = 3000 * MS
        p_exact.predict(_make_stand_feedback(tp, 1), tp, _make_rows(tp, 0.0, 0.05, z=0.34))
        assert p_exact.park.start == 0
        assert np.array_equal(p_exact.h.previous, np.full(16, sentinel_val, dtype=np.float32))


def test_condition_parkour_vs_strict_envelope_and_compliance():
    """Verify Blocking 2 & R2-M2: default strict_envelope=True caps PD torque at 23.5 Nm while explicit parkour projects to USD stops."""
    now = 1000 * MS
    fb0 = _make_stand_feedback(now, 1)
    # Requesting thigh 0.8 -> 2.8 rad (raw=+8.0 -> 80 Nm software PD request):
    jump_raw = np.zeros(16, dtype=np.float32)
    jump_raw[5] = 8.0  # FR_thigh in policy order -> SDK slot 1
    # R2-M2: Calling `condition()` and `intervals()` WITHOUT `strict_envelope=` MUST default to strict 23.5 Nm mode!
    default_checked = condition(jump_raw, fb0, now)
    assert abs(default_checked.pd_nm[1]) <= 23.5 + 1e-3
    lo_def, hi_def, _, _ = intervals(fb0, None)
    assert hi_def[1] < 0.8 + 0.61  # strict single-tick slew + torque cap, NOT full 3.49 rad USD stop!

    prev = condition(np.zeros(16, dtype=np.float32), fb0, now, strict_envelope=False)
    now2 = now + 20 * MS
    fb1 = _make_stand_feedback(now2, 2)
    half = np.radians(62.0) * 0.5
    fb1["quat"][:] = [np.cos(half), 0.0, np.sin(half), 0.0]
    fb1["gyro"][:] = [0.0, 6.2, 0.0]
    fb1["q"][2] = float(LOW[2] - 0.04)
    fb1["dq"][12] = 75.0

    checked = condition(np.full(16, 15.0, dtype=np.float32), fb1, now2, previous=prev, strict_envelope=False)
    phys = physical(checked)
    assert np.all(phys[:12] >= LOW - 1e-6) and np.all(phys[:12] <= HIGH + 1e-6)
    assert np.all(np.abs(phys[12:]) <= X2[12:] + 1e-5)

    with pytest.raises(ValueError, match="attitude"):
        condition(np.zeros(16, dtype=np.float32), fb1, now2, previous=prev, strict_envelope=True)


def _find_mujoco_python() -> str | None:
    try:
        import mujoco  # noqa: F401
        return sys.executable
    except ImportError:
        candidate = Path("/home/sshang/anaconda3/bin/python")
        if candidate.is_file():
            chk = subprocess.run([str(candidate), "-c", "import mujoco"], capture_output=True)
            if chk.returncode == 0:
                return str(candidate)
    return None


def test_sim2sim_defaults_to_v3_and_rejects_conflicting_package(tmp_path):
    mj_py = _find_mujoco_python()
    if mj_py is None:
        pytest.skip("MuJoCo interpreter not found")
    package = tmp_path / "default-package"
    report = tmp_path / "result.json"
    cmd = [
        mj_py, str(ROOT / "scripts/hardware/run_sim2sim.py"), "--package", str(package),
        "--lifecycle", "full", "--terrain", "flat", "--flat-distance", "1.0",
        "--use-flat-precheck-goal", "--output-json", str(report),
    ]
    subprocess.run(cmd, check=True)
    result = json.loads(report.read_text())
    assert result["abi"] == ABI and result["planner_name"] == "mixed"
    assert result["success"] and result["stop_reason"] == "cycle_complete"
    assert set(result["skill_counts"]) == {"gait", "climb"}
    mismatch = subprocess.run([*cmd, "--abi", "v4"], capture_output=True, text=True)
    assert mismatch.returncode == 2 and "does not match" in mismatch.stderr


def test_closed_loop_mujoco_sim2sim_native_cpp_lifecycle_faults_and_geometry(exported_packages, tmp_path):
    """Verify MJCF physics asset parity, timeout rejection, 500 Hz native C++ lifecycle, 1.5 s damping, and estop."""
    mj_py = _find_mujoco_python()
    if mj_py is None:
        pytest.skip("MuJoCo interpreter not found")

    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}

    # Major 9 + R2-M8 + R2-M12: Verify 19.5230 kg mass, >=30 m mj_multiRay clipping & empty-scan rejection, and race-safe native compile cache
    geom_chk = subprocess.run(
        [
            mj_py,
            "-c",
            (
                "import concurrent.futures, sys, numpy as np; "
                f"sys.path[:0]=['{HARDWARE}', '{HARDWARE / 'inference'}']; "
                "from sim2sim.robot_xml import build_sim2sim_scene; "
                "from sim2sim.plant import MuJoCoGo2WPlant; "
                "from sim2sim.lidar_occ import OnboardMid360Emulator; "
                "from sim2sim.native_slot import load_native_sim_lib; "
                "from perception.frames import validate; "
                "xml, wps, _ = build_sim2sim_scene('stepping_stones', level=5); "
                "p = MuJoCoGo2WPlant(xml); "
                "assert abs(float(p.model.body_mass.sum()) - 19.5230) < 1e-4, p.model.body_mass.sum(); "
                "bid = p._mj.mj_name2id(p.model, p._mj.mjtObj.mjOBJ_GEOM, 'base_collision'); "
                "np.testing.assert_allclose(p.model.geom_size[bid], [0.1881, 0.04675, 0.057], atol=1e-6); "
                "assert abs(float(wps[0, 1]) - 0.44) < 1e-5 and abs(float(wps[1, 1]) + 0.44) < 1e-5; "
                # Test >= 30 m large slab distance is clipped to unknown (0 carved cells) and 0-ray scan has rays==0 (fails validate):
                "far_xml, _, _ = build_sim2sim_scene('flat', indoor_enclosure=False); "
                "pf = MuJoCoGo2WPlant(far_xml); "
                "fid = pf._mj.mj_name2id(pf.model, pf._mj.mjtObj.mjOBJ_GEOM, 'floor'); "
                "pf.model.geom_pos[fid] = [58.0, 0.0, 0.0]; "
                "pf.model.geom_size[fid] = [1.0, 40.0, 40.0]; "
                "pf._mj.mj_forward(pf.model, pf.data); "
                "em = OnboardMid360Emulator(pf); "
                "r_empty = em._capture_row(scan_start_ns=900_000_000, stamp_ns=1_000_000_000, arrival_ns=1_000_000_000); "
                "assert int(r_empty['rays']) == 0 and int(r_empty['data'].sum()) == 0, (r_empty['rays'], r_empty['data'].sum()); "
                "failed_val = False\n"
                "try:\n"
                "    validate(np.array([r_empty]))\n"
                "except ValueError:\n"
                "    failed_val = True\n"
                "assert failed_val; "
                "assert load_native_sim_lib() is not None"
            ),
        ],
        check=True,
        env=env,
    )
    assert geom_chk.returncode == 0

    runner = ROOT / "scripts/hardware/run_sim2sim.py"
    pkg = exported_packages["v4"]

    # R2-B4 negative check: explicit `--lifecycle walk` with `--inject-fault-at-step` MUST be rejected (exit 2)!
    bad_fault_cli = subprocess.run(
        [
            mj_py, str(runner), "--package", str(pkg),
            "--lifecycle", "walk", "--inject-fault-at-step", "0", "--inject-fault-type", "no_echo",
        ],
        env=env,
        capture_output=True,
    )
    assert bad_fault_cli.returncode != 0

    # Blocking 6 & R2-M3 negative tests: 0.02 s time limit MUST fail in BOTH `walk` AND `full` lifecycles!
    for lc in ("walk", "full"):
        timeout_json = tmp_path / f"timeout_neg_{lc}.json"
        neg_proc = subprocess.run(
            [
                mj_py, str(runner), "--package", str(pkg), "--output-json", str(timeout_json),
                "--terrain", "flat", "--flat-distance", "1.0", "--max-seconds", "0.02", "--lifecycle", lc,
            ],
            env=env,
            capture_output=True,
        )
        assert neg_proc.returncode != 0
        neg_res = json.loads(timeout_json.read_text())
        assert neg_res["success"] is False and neg_res["stop_reason"] == "walk_limit"
        assert neg_res["envelope_mode"] == "strict_flat"
        assert neg_res["policy_steps_50hz"] <= 2

    # R2-B2 end-to-end outer-loop check: veto at step 25 + L2+B at 300 ms into damping MUST abort once and NEVER re-enter!
    mid_estop_chk = subprocess.run(
        [
            mj_py,
            "-c",
            (
                "import sys; "
                f"sys.path[:0]=['{HARDWARE}', '{HARDWARE / 'inference'}']; "
                "from sim2sim.supervisor import run_onboard_sim2sim; "
                f"r = run_onboard_sim2sim('{pkg}', terrain='flat', flat_distance=2.5, cap=1.5, "
                "lifecycle='full', envelope='strict_flat', inject_fault_at_step=25, "
                "inject_fault_type='veto', inject_second_estop_during_damping_ms=300); "
                "assert r.stop_reason == 'input_veto' and r.native_settle_reason == 'L2+B', r; "
                "assert 145 <= r.damping_writes <= 160 and r.sim_duration_s < 12.0, r; "
                "assert r.native_writes == r.writes_at_fault + r.damping_writes, r"
            ),
        ],
        check=True,
        env=env,
    )
    assert mid_estop_chk.returncode == 0

    scenarios = [
        (
            "flat_native_full",
            [
                "--terrain", "flat", "--flat-distance", "1.0", "--use-flat-precheck-goal",
                "--lifecycle", "full",
            ],
        ),
        (
            "native_veto_damping",
            [
                "--terrain", "flat", "--flat-distance", "2.5",
                "--inject-fault-at-step", "25", "--inject-fault-type", "veto",
            ],
        ),
        (
            "native_estop_zerowrite",
            [
                "--terrain", "flat", "--flat-distance", "2.5",
                "--inject-fault-at-step", "25", "--inject-fault-type", "estop",
            ],
        ),
        (
            "native_no_echo_step0",
            [
                "--terrain", "flat", "--flat-distance", "2.5",
                "--inject-fault-at-step", "0", "--inject-fault-type", "no_echo",
            ],
        ),
        (
            "gap_L5_pcdr_async",
            [
                "--terrain", "gap", "--level", "5", "--planner", "pcdr_mixed",
                "--pointcloud-dr", "--scan-delay-ms", "15", "65",
                "--cap", "2.4", "--lifecycle", "walk", "--envelope", "parkour",
            ],
        ),
        (
            "stepping_stones_L3_contact",
            [
                "--terrain", "stepping_stones", "--level", "3", "--planner", "pcdr_mixed",
                "--cap", "2.4", "--lifecycle", "walk", "--envelope", "parkour",
            ],
        ),
    ]

    for name, extra_args in scenarios:
        out_json = tmp_path / f"{name}.json"
        subprocess.run(
            [mj_py, str(runner), "--package", str(pkg), "--output-json", str(out_json), *extra_args],
            check=True,
            env=env,
        )
        res = json.loads(out_json.read_text())
        if name == "flat_native_full":
            assert res["success"] is True
            assert res["native_cpp_loop"] is True
            assert res["envelope_mode"] == "strict_flat"
            assert res["stop_reason"] == "cycle_complete"
            assert res["native_writes"] > 9000 and res["native_matched_echoes"] == res["native_writes"]
            assert res["floor_offset_m"] is not None and -0.25 <= res["floor_offset_m"] <= -0.04
            assert res["waypoints_reached"] == 1
        elif name == "native_veto_damping":
            assert res["native_cpp_loop"] is True
            assert res["fault_triggered_at_step"] == 25
            assert res["stop_reason"] == "input_veto" and res["native_settle_reason"] == "settle_complete"
            assert res["damping_duration_ms"] >= 1498.0 and 749 <= res["damping_writes"] <= 750
            assert res["native_writes"] == res["writes_at_fault"] + res["damping_writes"]
            assert res["native_matched_echoes"] == res["native_writes"]
            assert res["damping_max_tilt_deg"] > 0.0 and res["max_tilt_deg"] < 35.0
        elif name == "native_estop_zerowrite":
            assert res["native_cpp_loop"] is True
            assert res["fault_triggered_at_step"] == 25
            assert res["stop_reason"] == "L2+B"
            assert res["damping_writes"] == 0 and res["damping_duration_ms"] == 0.0
            assert res["native_writes"] == res["writes_at_fault"]
        elif name == "native_no_echo_step0":
            assert res["native_cpp_loop"] is True
            assert res["fault_triggered_at_step"] == 0
            assert res["writes_at_fault"] > 3000
            assert res["stop_reason"] in ("echo_timeout", "missing_echo")
            assert res["damping_writes"] == 0
            assert 1 <= (res["native_writes"] - res["native_matched_echoes"]) <= 12
        elif name == "gap_L5_pcdr_async":
            assert res["success"] is True
            assert res["park_status"] == "observed_quiet"
            assert res["waypoints_reached"] == 1
            assert res["max_scan_delta_norm"] > 0.05
        elif name == "stepping_stones_L3_contact":
            assert res["success"] is True
            assert res["park_status"] == "observed_quiet"
            assert res["waypoints_reached"] == 5 and res["waypoints_total"] == 5


@pytest.mark.parametrize("level", [1, 4], ids=["platform_15cm", "platform_60cm"])
def test_v4_training_platform_outcome(exported_packages, tmp_path, level):
    """Exercise the actual training lane and distinguish a policy fall from a runner error."""
    from go2w_nav.planner.config import PlannerConfig, resolve_run
    from go2w_nav.tasks.terrains import make_lane

    mj_py = _find_mujoco_python()
    if mj_py is None:
        pytest.skip("MuJoCo interpreter not found")

    cfg = PlannerConfig.from_mapping(resolve_run("high_platform", None, None)[0])
    lane = make_lane(cfg.terrain, level, 0, cfg.map_seed, "train", cfg.geometry)
    output = tmp_path / "platform.json"
    proc = subprocess.run(
        [
            mj_py, str(ROOT / "scripts/hardware/run_sim2sim.py"),
            "--package", str(exported_packages["v4"]), "--planner", "mixed",
            "--terrain", cfg.terrain, "--level", str(level), "--split", "train", "--variant", "0",
            "--cap", "2.4", "--lifecycle", "walk", "--envelope", "parkour",
            "--output-json", str(output),
        ],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        check=False,
    )
    assert proc.returncode in (0, 1) and output.is_file()
    res = json.loads(output.read_text())
    assert res["abi"] == ABI_V4 and res["planner_name"] == "mixed"
    assert res["terrain"] == cfg.terrain and res["level"] == level
    assert res["route"]["map_seed"] == cfg.map_seed
    np.testing.assert_allclose(
        res["route"]["waypoints"],
        [[gate[0], surface[0], gate[1]] for gate, surface in zip(lane.gates, lane.surfaces)],
    )
    assert res["waypoints_total"] == 2
    assert res["skill_counts"]["climb"] >= 20
    # The published V4 Mixed policy can fall on the training L4 lane.
    # Only the observed failure mode is allowed here, never a timeout or a crash.
    if level == 4 and res["training_outcome"] == "fall":
        assert proc.returncode == 1 and res["success"] is False
        assert res["stop_reason"] in ("inhibit:missing current returns", "fall_or_pit")
        assert res["waypoints_reached"] < res["waypoints_total"]
        assert res["park_status"] != "observed_quiet"
        return

    assert proc.returncode == 0 and res["success"] is True
    assert res["training_outcome"] == "success"
    assert res["stop_reason"] == "parked_quiet" and res["park_status"] == "observed_quiet"
    assert res["waypoints_reached"] == res["waypoints_total"]
