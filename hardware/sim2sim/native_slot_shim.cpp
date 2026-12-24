// Zero-DDS native C++ Guard/Planner/Cycle bridge for 1:1 closed-loop MuJoCo Sim2Sim.
// Compiles the exact production headers (`hardware/control/stand/{gate,planner,cycle}.hpp`
// and `handoff/session.hpp`) with injectable monotonic clock, LowState, pad keys, ownership, and echoes.
#define GO2W_INSERT
#include "../control/stand/gate.hpp"
#include <string>
#include <cstdio>

namespace {
struct SimSession {
    rig::Guard g;
    unsigned delivered = 0;
    int64_t last_cmd_ns = 0;
    std::string custom_trip_reason;
    std::string custom_settle_reason;
};

static rig::Low build_low(
    uint32_t tick,
    const float* q16,
    const float* dq16,
    const float* quat4,
    const float* gyro3,
    const float* acc3,
    uint16_t key_bits,
    uint8_t soc,
    uint8_t motor_mode,
    int16_t motor_temp
) {
    rig::Low a{};
    a.tick() = tick;
    a.bms_state().soc() = soc;
    a.wireless_remote()[0] = 0x55;
    a.wireless_remote()[1] = 0x51;
    a.wireless_remote()[2] = static_cast<uint8_t>(key_bits & 0xffu);
    a.wireless_remote()[3] = static_cast<uint8_t>((key_bits >> 8) & 0xffu);
    for (int i = 0; i < 4; ++i) a.imu_state().quaternion()[i] = quat4[i];
    for (int i = 0; i < 3; ++i) {
        a.imu_state().gyroscope()[i] = gyro3[i];
        a.imu_state().accelerometer()[i] = acc3[i];
    }
    for (int i = 0; i < 16; ++i) {
        auto& m = a.motor_state()[i];
        m.mode() = motor_mode;
        m.temperature() = motor_temp;
        m.q() = q16[i];
        m.dq() = dq16[i];
        m.tau_est() = 0.f;
    }
    return a;
}
}  // namespace

extern "C" {

void* sim_create(int parkour_mode) {
    auto* s = new SimSession();
    s->g.planner.configure(parkour_mode != 0);
    return s;
}

void sim_destroy(void* handle) {
    delete static_cast<SimSession*>(handle);
}

int sim_arm(
    void* handle,
    int64_t now_ns,
    uint32_t tick,
    const float* q16,
    const float* dq16,
    const float* quat4,
    const float* gyro3,
    const float* acc3
) {
    auto* s = static_cast<SimSession*>(handle);
    auto a = build_low(tick, q16, dq16, quat4, gyro3, acc3, 0, 80, 1, 30);
    if (!s->g.sample(a, now_ns)) return -1;
    if (!s->g.release(now_ns)) return -2;
    if (!s->g.arm(now_ns)) return -3;
    return 0;
}

int sim_sample(
    void* handle,
    int64_t now_ns,
    uint32_t tick,
    const float* q16,
    const float* dq16,
    const float* quat4,
    const float* gyro3,
    const float* acc3,
    uint16_t key_bits,
    uint8_t motor_mode,
    int16_t motor_temp
) {
    auto* s = static_cast<SimSession*>(handle);
    auto a = build_low(tick, q16, dq16, quat4, gyro3, acc3, key_bits, 80, motor_mode, motor_temp);
    bool ok = s->g.settling ? s->g.sample_settling(a, now_ns) : s->g.sample(a, now_ns);
    return ok ? 0 : -1;
}

int sim_slot_poll(
    void* handle,
    int64_t now_ns,
    int64_t arrival_ns,
    int64_t grid_ns,
    rig::Feedback* out_fb,
    int64_t* meta5
) {
    auto* s = static_cast<SimSession*>(handle);
    auto& g = s->g;
    auto& p = g.planner;
    if (!out_fb || !meta5 || g.phase == rig::Guard::latched) return -1;
    if (arrival_ns <= 0 || arrival_ns > grid_ns || grid_ns > now_ns || now_ns - arrival_ns >= 200 * passive::ms ||
        arrival_ns < p.arrival || grid_ns < p.grid || (grid_ns == p.grid && arrival_ns != p.arrival) ||
        (p.pulse && now_ns - p.pulse >= 20 * passive::ms)) {
        g.trip("sensor_or_worker_timeout", now_ns);
        return -1;
    }
    p.pulse = now_ns;
    p.arrival = arrival_ns;
    p.grid = grid_ns;
    meta5[0] = g.phase;
    meta5[1] = p.stage;
    meta5[2] = p.steps;
    meta5[3] = p.deadline;
    meta5[4] = p.issued_grid;
    if (!p.pending || p.token == s->delivered) return 0;
    if (now_ns >= p.deadline || !rig::feedback_current(now_ns, p.source) || !rig::feedback_current(now_ns, g.last) ||
        (p.steps % 5 == 0 && (p.issued_grid <= 0 || p.issued_grid < p.previous_stamp || grid_ns < p.issued_grid ||
                              p.issued_arrival <= 0 || now_ns - p.issued_arrival >= 170 * passive::ms))) {
        g.trip("inference_input_expired", now_ns);
        return -1;
    }
    *out_fb = p.issued_sample;
    s->delivered = p.token;
    return static_cast<int>(s->delivered);
}

int sim_motion_detail(void* handle, char* buffer, int size) {
    if (!handle || !buffer || size <= 0) return -1;
    const auto& record = static_cast<SimSession*>(handle)->g.motion;
    return std::snprintf(buffer, size, "%s", record.describe().c_str());
}

int sim_slot_reply(void* handle, int64_t now_ns, unsigned token, const float* values, int parked, unsigned skill) {
    auto* s = static_cast<SimSession*>(handle);
    auto& g = s->g;
    if (g.phase != rig::Guard::running || !token || token != s->delivered || (parked != 0 && parked != 1) ||
        !g.planner.accept(now_ns, token, values, parked == 1, skill)) {
        g.trip("bad_or_late_reply", now_ns);
        return -1;
    }
    return 0;
}

void sim_trip(void* handle, int64_t now_ns, const char* why) {
    auto* s = static_cast<SimSession*>(handle);
    s->custom_trip_reason = why ? why : "input_veto";
    if (s->g.settling) {
        s->custom_settle_reason = s->custom_trip_reason;
        s->g.abort_settling(s->custom_settle_reason.c_str(), now_ns);
    }
    s->g.trip(s->custom_trip_reason.c_str(), now_ns);
}

int sim_begin_settling(void* handle, int64_t now_ns) {
    auto* s = static_cast<SimSession*>(handle);
    return s->g.begin_settling(now_ns) ? 1 : 0;
}

int sim_write_step(
    void* handle,
    int64_t now_ns,
    int sole_ok,
    int deliver_echo,
    float* out_q16,
    float* out_dq16,
    float* out_kp16,
    float* out_kd16,
    int* out_wrote
) {
    auto* s = static_cast<SimSession*>(handle);
    auto& g = s->g;
    *out_wrote = 0;

    if (g.settling) {
        if (g.writes > g.matched && now_ns - (g.matched ? s->last_cmd_ns : g.settle_start) >= 20 * passive::ms) {
            g.abort_settling("echo_timeout", now_ns);
            return 0;
        }
        bool do_write = false;
        if (!g.step_settling(now_ns, sole_ok != 0, do_write)) return 0;
        if (do_write) {
            if (g.packet.value.crc() != go2w::checksum(g.packet.bytes)) {
                g.abort_settling("bad_crc", now_ns);
                return 0;
            }
            for (int i = 0; i < 16; ++i) {
                const auto& m = g.packet.value.motor_cmd()[i];
                out_q16[i] = m.q();
                out_dq16[i] = m.dq();
                out_kp16[i] = m.kp();
                out_kd16[i] = m.kd();
            }
            *out_wrote = 1;
            if (deliver_echo) {
                s->last_cmd_ns = now_ns;
                g.echo(g.packet.value, now_ns);
            }
        }
        return g.settling ? 1 : 0;
    }

    if (!g.planner.fresh(now_ns)) {
        g.trip("input_timeout", now_ns);
        return 0;
    }
    if (g.writes > g.matched && now_ns - (g.matched ? s->last_cmd_ns : g.started) >= 20 * passive::ms) {
        g.trip("echo_timeout", now_ns);
        return 0;
    }
    if (g.next(now_ns, sole_ok != 0)) {
        if (g.packet.value.crc() != go2w::checksum(g.packet.bytes)) {
            g.trip("bad_crc", now_ns);
            return 0;
        }
        for (int i = 0; i < 16; ++i) {
            const auto& m = g.packet.value.motor_cmd()[i];
            out_q16[i] = m.q();
            out_dq16[i] = m.dq();
            out_kp16[i] = m.kp();
            out_kd16[i] = m.kd();
        }
        *out_wrote = 1;
        if (deliver_echo) {
            s->last_cmd_ns = now_ns;
            g.echo(g.packet.value, now_ns);
        }
    }
    return g.phase != rig::Guard::latched ? 1 : 0;
}

void sim_get_state(
    void* handle,
    int* out_ints,
    int64_t* out_times,
    char* reason_buf,
    int reason_cap,
    char* settle_buf,
    int settle_cap
) {
    auto* s = static_cast<SimSession*>(handle);
    const auto& g = s->g;
    out_ints[0] = static_cast<int>(g.phase);
    out_ints[1] = static_cast<int>(g.planner.stage);
    out_ints[2] = static_cast<int>(g.cycle.phase);
    out_ints[3] = g.settling ? 1 : 0;
    out_ints[4] = g.settle_done ? 1 : 0;
    out_ints[5] = static_cast<int>(g.writes);
    out_ints[6] = static_cast<int>(g.matched);
    out_ints[7] = static_cast<int>(g.settle_writes);
    out_ints[8] = g.settle_attempted ? 1 : 0;
    out_ints[9] = g.hard_fault ? 1 : 0;
    out_times[0] = g.settle_first_write ? g.settle_first_write : g.settle_start;
    out_times[1] = g.settle_last_write;
    std::snprintf(reason_buf, reason_cap, "%s", g.reason ? g.reason : "none");
    std::snprintf(settle_buf, settle_cap, "%s", g.settle_reason ? g.settle_reason : "none");
}

}  // extern "C"
