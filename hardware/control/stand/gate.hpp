#pragma once
#include "cycle.hpp"
#include <iomanip>
#include <sstream>
#include "../damping/gate.hpp"
#ifdef GO2W_INSERT
#include "planner.hpp"
#endif

namespace rig {
using namespace passive;
// Frozen from the rejected feedback, never from measured (the last good sample).
struct MotionRecord {
    MotionIssue issue;
    State state;
    std::array<float,4> quat{};
    std::array<float,3> gyro{};
    Motion mode=Motion::supported;
    int64_t mono_ns=0,previous_feedback_ns=0,grid_ns=0;
    uint64_t unacknowledged=0;
    uint32_t tick=0;
    unsigned skill=0,step=0;
    const char* stage="cycle";
    Cycle::Phase phase=Cycle::settle;

    // Only called after output has stopped. SDK order, SI units.
    std::string describe()const{
        if(!issue.code)return {};
        constexpr const char* motors[]={"FR_hip","FR_thigh","FR_calf","FL_hip","FL_thigh","FL_calf",
            "RR_hip","RR_thigh","RR_calf","RL_hip","RL_thigh","RL_calf","FR_wheel","FL_wheel","RR_wheel","RL_wheel"};
        constexpr const char* skills[]={"none","Gait","Climb","Rolling","Trot","Bound"};
        constexpr const char* phases[]={"settle","align","rise","hold","lower","rest","unload","passive","done","fault"};
        std::ostringstream out;
        out<<std::setprecision(9)<<"MOTION_DETAIL code="<<issue.code
           <<" motor="<<(issue.motor<0?"IMU":motors[issue.motor])<<" sdk="<<issue.motor
           <<" actual="<<issue.value<<" op="<<issue.op<<" limit="<<issue.limit<<" unit="<<issue.unit
           <<" skill="<<(skill<6?skills[skill]:"unknown")<<" step="<<step
           <<" mode="<<(mode==Motion::supported?"supported":mode==Motion::flat_policy?"flat_policy":"policy")
           <<" stage="<<stage<<" cycle_phase="<<phases[phase]<<" tick="<<tick<<" mono_ns="<<mono_ns;
        out<<" previous_feedback_age_ms="<<(previous_feedback_ns?(mono_ns-previous_feedback_ns)/1e6:-1)
           <<" latest_grid_age_ms="<<(grid_ns?(mono_ns-grid_ns)/1e6:-1)
           <<" unmatched_echoes="<<unacknowledged;
        if(issue.motor>=0)out<<" signed_dq="<<state.dq[issue.motor];
        auto degrees=[](float v){return 2*std::asin(std::sqrt(std::clamp(double(v),0.,1.)))*180/3.141592653589793;};
        if(std::string(issue.unit)=="tilt2")out<<" limit_deg="<<degrees(issue.limit);
        out<<" tilt_deg="<<degrees(state.tilt2)<<" tilt2="<<state.tilt2<<" gyro_norm="<<state.gyro;
        auto series=[&](const char* key,const auto& values){
            out<<" "<<key<<"="<<values[0];
            for(unsigned i=1;i<values.size();++i)out<<","<<values[i];
        };
        series("quat_wxyz",quat);series("gyro_xyz",gyro);series("q",state.q);series("dq",state.dq);
        return out.str();
    }
};

// Reuse only the passive *pre-start* handshake. The passive writer is never run.
struct Guard : passive::Gate {
    Cycle cycle;
#ifdef GO2W_INSERT
    Planner planner;
    // In-memory diagnostics only. Count pairs wholly within the policy
    // segment, including braking. Never refresh the watchdog from here.
    int64_t walk_previous=0,walk_max_gap=0,walk_peak_at=0;
    unsigned walk_samples=0;
#endif
    MotionRecord motion;
    State measured;
    Packet packet;
    std::array<Cmd,12> expected{};
    uint64_t matched=0;
    int64_t gap=0,peak_feedback_age=0;
    float leg_peak=0,wheel_peak=0,gyro_peak=0;
    bool hard_fault=false,settling=false,settle_draining=false,settle_done=false,settle_attempted=false,settle_fresh_tick=false,settle_cap_hit=false;
    int64_t settle_start=0,settle_first_write=0,settle_last_write=0,settle_drain_start=0,final_stop=0;
    unsigned settle_writes=0;
    const char* hard_reason="none";
    const char* settle_reason="none";
    int64_t max_session_ns()const{
#ifdef GO2W_INSERT
        return planner.session_limit();
#else
        return 16000*ms;
#endif
    }
    uint64_t max_session_writes()const{
#ifdef GO2W_INSERT
        return static_cast<uint64_t>(max_session_ns()/(2*ms));
#else
        return 8000;
#endif
    }
    bool trip(const char* why,int64_t t){
        Gate::trip(why,t);
        if(!final_stop)final_stop=halt;
        return false;
    }
    bool mark_hard_fault(const char* why,int64_t t){
        if(!hard_fault){hard_fault=true;hard_reason=why;}
        if(settling)abort_settling(why,t);
        return trip(why,t);
    }
    static bool inspect_hard_fault(const Low& a,const char*& why){
        const auto& pad=a.wireless_remote();
        unsigned key=pad[2]+256*pad[3];
        if((key&stop)==stop){why="L2+B";return true;}
        for(int i=0;i<16;++i){
            const auto& j=a.motor_state()[i];
            if(j.mode()!=1 || !std::isfinite(j.q()) || !std::isfinite(j.dq()) ||
               !std::isfinite(j.tau_est()) || j.temperature()>=60){
                why="motor";return true;
            }
        }
        const auto& imu=a.imu_state();
        const auto& q=imu.quaternion();
        float n=0;
        for(float x:q){if(!std::isfinite(x)){why="orientation";return true;}n+=x*x;}
        if(!(std::abs(n-1)<.01f)){why="orientation";return true;}
        for(float x:imu.gyroscope())if(!std::isfinite(x)){why="orientation";return true;}
        return false;
    }
    bool poll(int64_t t){
        if(phase!=running)return Gate::poll(t);
        if(!feedback_current(t,last))return trip("feedback_timeout",t);
        if(t-started>=max_session_ns() || writes>=max_session_writes())return trip("time_limit",t);
        if(t-(sent?sent:started)>=20*ms)return trip("writer_timeout",t);
        if(!sent && t-started>5*ms)return trip("start_gap",t);
        if(writes-matched>=expected.size())return trip("missing_echo",t);
        return true;
    }
    bool sample(const Low& a,int64_t t){
        const auto& pad=a.wireless_remote();
        unsigned key=pad[2]+256*pad[3];
        if(phase==latched){
            const char* hwhy=nullptr;
            if(inspect_hard_fault(a,hwhy)){
                if(!hard_fault){hard_fault=true;hard_reason=hwhy;}
                if(settling)abort_settling(hwhy,t);
            }else if(started && (pad[0]!=0x55 || pad[1]!=0x51)){
                if(!hard_fault){hard_fault=true;hard_reason="pad_lost";}
                if(settling)abort_settling("pad_lost",t);
            }else if(started && !battery_ok(a)){
                if(!hard_fault){hard_fault=true;hard_reason="battery";}
                if(settling)abort_settling("battery",t);
            }else if(started && a.tick()<tick){
                if(!hard_fault){hard_fault=true;hard_reason="tick_reversal";}
                if(settling)abort_settling("tick_reversal",t);
            }
            return false;
        }
        if((key&stop)==stop)return mark_hard_fault("L2+B",t);
        if(!poll(t))return false;
        State v;
        for(int i=0;i<16;++i){
            const auto& j=a.motor_state()[i];
            if(j.mode()!=1 || !std::isfinite(j.q()) || !std::isfinite(j.dq()) ||
               !std::isfinite(j.tau_est()) || j.temperature()>=60)
                return mark_hard_fault("motor",t);
            v.q[i]=j.q();v.dq[i]=j.dq();
        }
        const auto& imu=a.imu_state();
        const auto& q=imu.quaternion();
        float n=0;
        for(float x:q){if(!std::isfinite(x))return mark_hard_fault("orientation",t);n+=x*x;}
        if(!(std::abs(n-1)<.01f))return mark_hard_fault("orientation",t);
        v.tilt2=q[1]*q[1]+q[2]*q[2];
        for(float x:imu.gyroscope()){
            if(!std::isfinite(x))return mark_hard_fault("orientation",t);
            v.gyro+=x*x;
        }
        v.gyro=std::sqrt(v.gyro);
#ifdef GO2W_INSERT
        const bool driving=planner.stage==Planner::moving && planner.have && !planner.parked;
        const Motion m_mode=!driving?Motion::supported:(planner.parkour_mode?Motion::policy:Motion::flat_policy);
#else
        const Motion m_mode=Motion::supported;
#endif
        if(!valid(v,m_mode,&motion.issue)){
            motion.state=v;motion.mode=m_mode;motion.tick=a.tick();motion.mono_ns=t;
            motion.phase=cycle.phase;
            motion.previous_feedback_ns=last;motion.unacknowledged=writes-matched;
            std::copy_n(q.begin(),4,motion.quat.begin());
            std::copy_n(imu.gyroscope().begin(),3,motion.gyro.begin());
#ifdef GO2W_INSERT
            constexpr const char* stages[]={"rising","ready","requested","moving","returning"};
            motion.stage=stages[planner.stage];motion.grid_ns=planner.grid;
            if(planner.stage==Planner::returning)motion.phase=planner.descent.phase;
#endif
            return trip("motion",t);
        }
        if(phase!=running){
            if(!folded(v)||!quiet(v))return trip("folded_start_required",t);
            if(!Gate::sample(a,t))return false;
        }else{
            if(pad[0]!=0x55||pad[1]!=0x51)return mark_hard_fault("pad_lost",t);
#ifdef GO2W_INSERT
            if(!planner.remote_loop && key && key!=l2 && key!=f1)return trip("key_override",t);
            const bool trigger=planner.remote_loop?(key&l2)!=0:key==l2;
#else
            if(key && key!=l2)return trip("key_override",t);
            const bool trigger=key==l2;
#endif
            float axes[5];std::memcpy(axes,pad.data()+4,sizeof axes);
            for(int i=0;i<5;++i)
                if(!(std::abs(axes[i])<=((trigger && i==3)?1.f:.08f)))return trip("axis",t);
            if(!battery_ok(a))return mark_hard_fault("battery",t);
            if(a.tick()<tick)return mark_hard_fault("tick_reversal",t);
            if(a.tick()==tick){
#ifdef GO2W_INSERT
                if(planner.remote_loop){
                    if(keys!=key)planner.discard_press();
                    return true; // duplicate ticks never refresh last or authorize walking
                }
#endif
                return keys==key || trip("ambiguous_key",t);
            }
#ifdef GO2W_INSERT
            if(!planner.button(key,t))return trip("unexpected_f1",t);
#endif
            last=t;tick=a.tick();keys=key;
        }
        if(last==t)measured=v;
#ifdef GO2W_INSERT
        if(last==t && !planner.observe(a,t))return mark_hard_fault("invalid_acc",t);
        if(phase==running && planner.stage==Planner::moving && !planner.parked){
            if(walk_samples && t-walk_previous>walk_max_gap){
                walk_max_gap=t-walk_previous;
                walk_peak_at=t-planner.base;
            }
            ++walk_samples;
            walk_previous=t;
        }
#endif
        return true;
    }
    void echo(const Cmd& c,int64_t t){
        if(phase<waiting)return;
        if(matched<writes && c==expected[matched%expected.size()])++matched;
        else{
            if(settling)abort_settling("unexpected_command",t);
            trip("unexpected_command",t);
        }
    }
    bool next(int64_t t,bool sole){
        if(!poll(t))return false;
        if(!sole)return trip("ownership",t);
        if(phase!=running || (sent && t-sent<2*ms))return false;
        peak_feedback_age=std::max(peak_feedback_age,t-last);
        // Use the latest validated sample until poll() expires it. Only a
        // distinct feedback tick can update last, never a write or an echo.
        Ref r;
#ifdef GO2W_INSERT
        if(!planner.step(t,started,measured,r,cycle))return trip(planner.reason,t);
#else
        if(!cycle.step(double(t-started)/ms,measured,r))return trip(cycle.reason,t);
#endif
        for(int i=0;i<16;++i){
            auto& peak=i<12?leg_peak:wheel_peak;
            peak=std::max(peak,std::abs(measured.dq[i]));
            auto& j=packet.value.motor_cmd()[i];
            j.q()=r.q[i];j.kp()=r.kp[i];j.kd()=r.kd[i];
#ifdef GO2W_INSERT
            if(i>=12){j.q()=0;j.dq()=r.q[i];}
#endif
        }
#ifdef GO2W_INSERT
        // Keep the tag of the last output, not a newly accepted, unwritten reply.
        const bool driving=planner.stage==Planner::moving && planner.have && !planner.parked;
        motion.skill=driving?planner.accepted_skill:0;
        motion.step=driving?planner.steps:0;
#endif
        gyro_peak=std::max(gyro_peak,measured.gyro);
        packet.value.crc()=go2w::checksum(packet.bytes);
        expected[writes%expected.size()]=packet.value;
        if(sent)gap=std::max(gap,t-sent);
        sent=t;++writes;
        return true;
    }
    static bool operational_settle_allowed(const std::string& r){
        return r=="sensor_or_worker_stale" || r=="sensor_or_worker_timeout" ||
               r=="input_timeout" || r=="input_veto" || r=="missed_scan" ||
               r=="missed_step" || r=="inference_timeout" || r=="inference_input_expired" ||
               r=="bad_or_late_reply" || r=="no_start_scan" || r=="walk_limit" ||
               r=="unstable_stand" || r=="lost_stance" ||
               r=="hold_tracking" || r=="tracking" || r=="parking_not_quiet" ||
               r=="nonzero_park" || r=="leg_target" || r=="wheel_target" ||
               r=="motor_envelope" || r=="motion";
    }
    bool active_elevated_phase()const{
#ifdef GO2W_INSERT
        const Cycle& cyc=(planner.stage==Planner::returning)?planner.descent:cycle;
#else
        const Cycle& cyc=cycle;
#endif
        const Cycle::Phase ph=(cyc.phase==Cycle::fault)?cyc.last_active_phase:cyc.phase;
        return ph==Cycle::align || ph==Cycle::rise || ph==Cycle::hold || ph==Cycle::lower;
    }
    bool can_settle_damping(int64_t t=0)const{
        if(phase!=latched || hard_fault || settling || settle_done || settle_attempted || !writes || !started || !last)
            return false;
        const int64_t ref_t=t>0?t:halt;
        if(ref_t-started>=max_session_ns() || writes>=max_session_writes())return false;
        if(writes-matched>=expected.size())return false;
        if(!active_elevated_phase())return false;
        return operational_settle_allowed(std::string(reason));
    }
    bool begin_settling(int64_t t){
        if(!can_settle_damping(t) || !feedback_current(t,last)){
            if(hard_fault && std::string(settle_reason)=="none")settle_reason=hard_reason;
            return false;
        }
        settle_attempted=true;
        settling=true;
        settle_draining=false;
        settle_fresh_tick=false;
        settle_cap_hit=false;
        settle_start=t;
        settle_first_write=0;
        settle_drain_start=0;
        settle_reason="settling";
        final_stop=std::max(final_stop,t);
        return true;
    }
    bool abort_settling(const char* why,int64_t t=0){
        if(settling){
            settling=false;
            settle_draining=false;
            settle_reason=why;
            if(t>0)final_stop=std::max(final_stop,t);
        }
        return false;
    }
    bool sample_settling(const Low& a,int64_t t){
        if(!settling)return false;
        const auto& pad=a.wireless_remote();
        unsigned key=pad[2]+256*pad[3];
        if((key&stop)==stop){
            if(!hard_fault){hard_fault=true;hard_reason="L2+B";}
            return abort_settling("L2+B",t);
        }
        if(!feedback_current(t,last))return abort_settling("feedback_timeout",t);
        if(pad[0]!=0x55 || pad[1]!=0x51){
            if(!hard_fault){hard_fault=true;hard_reason="pad_lost";}
            return abort_settling("pad_lost",t);
        }
        if(!battery_ok(a)){
            if(!hard_fault){hard_fault=true;hard_reason="battery";}
            return abort_settling("battery",t);
        }
        State v;
        for(int i=0;i<16;++i){
            const auto& j=a.motor_state()[i];
            if(j.mode()!=1 || !std::isfinite(j.q()) || !std::isfinite(j.dq()) ||
               !std::isfinite(j.tau_est()) || j.temperature()>=60){
                if(!hard_fault){hard_fault=true;hard_reason="motor";}
                return abort_settling("motor",t);
            }
            v.q[i]=j.q();v.dq[i]=j.dq();
        }
        const auto& imu=a.imu_state();
        const auto& q=imu.quaternion();
        float n=0;
        for(float x:q){
            if(!std::isfinite(x)){
                if(!hard_fault){hard_fault=true;hard_reason="orientation";}
                return abort_settling("orientation",t);
            }
            n+=x*x;
        }
        if(!(std::abs(n-1)<.01f)){
            if(!hard_fault){hard_fault=true;hard_reason="orientation";}
            return abort_settling("orientation",t);
        }
        v.tilt2=q[1]*q[1]+q[2]*q[2];
        for(float x:imu.gyroscope()){
            if(!std::isfinite(x)){
                if(!hard_fault){hard_fault=true;hard_reason="orientation";}
                return abort_settling("orientation",t);
            }
            v.gyro+=x*x;
        }
        v.gyro=std::sqrt(v.gyro);
        if(a.tick()<tick){
            if(!hard_fault){hard_fault=true;hard_reason="tick_reversal";}
            return abort_settling("tick_reversal",t);
        }
        if(a.tick()==tick)return true; // duplicate tick never refreshes feedback watchdog `last` or post-veto `settle_fresh_tick`
        last=t;tick=a.tick();keys=key;measured=v;settle_fresh_tick=true;
        return true;
    }
    bool step_settling(int64_t t,bool sole,bool& do_write){
        do_write=false;
        if(!settling)return false;
        if(hard_fault)return abort_settling(hard_reason,t);
        if(!sole)return abort_settling("ownership",t);
        if(!feedback_current(t,last))return abort_settling("feedback_timeout",t);
        if(writes-matched>=expected.size())return abort_settling("missing_echo",t);
        const bool duration_done=(settle_first_write>0 && t-settle_first_write>=1500*ms);
        const bool budget_done=(t-started>=max_session_ns() || writes>=max_session_writes());
        if(!settle_draining && (duration_done || budget_done)){
            settle_draining=true;
            settle_drain_start=t;
            settle_cap_hit=(!duration_done && budget_done);
        }
        if(settle_draining){
            if(matched==writes){
                settling=false;
                settle_draining=false;
                settle_done=true;
                settle_reason=settle_cap_hit?"settle_budget_limit":"settle_complete";
                final_stop=std::max(final_stop,t);
                return false;
            }
            if(t-settle_drain_start>=20*ms || (settle_last_write && t-settle_last_write>=20*ms))
                return abort_settling("echo_timeout",t);
            return true;
        }
        if(t-(sent?sent:settle_start)>=20*ms)return abort_settling("writer_timeout",t);
        // Require a fresh post-veto validated incrementing MCU tick before writing the first damping packet.
        if(!settle_fresh_tick){
            if(t-settle_start>=20*ms)return abort_settling("writer_timeout",t);
            return true;
        }
        if(sent && t-sent<2*ms)return true;
        fill_damping(packet,measured);
        expected[writes%expected.size()]=packet.value;
        if(sent)gap=std::max(gap,t-sent);
        if(!settle_first_write)settle_first_write=t;
        sent=t;settle_last_write=t;final_stop=std::max(final_stop,t);
        ++writes;++settle_writes;
        do_write=true;
        return true;
    }
    void fill_damping(Packet& out,const State& s)const{
        for(int i=0;i<16;++i){
            auto& j=out.value.motor_cmd()[i];
            j.mode()=1; j.kp()=0.f; j.tau()=0.f; j.dq()=0.f;
            j.q()=i<12 ? s.q[i] : 0.f;
            j.kd()=i<12 ? 4.f : 1.f;
        }
        out.value.crc()=go2w::checksum(out.bytes);
    }
};
}
