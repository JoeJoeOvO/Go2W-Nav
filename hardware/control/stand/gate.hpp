#pragma once
#include "cycle.hpp"
#include "../damping/gate.hpp"
#ifdef GO2W_INSERT
#include "planner.hpp"
#endif

namespace rig {
using namespace passive;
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
    State measured;
    Packet packet;
    std::array<Cmd,12> expected{};
    unsigned matched=0;
    int64_t gap=0,peak_feedback_age=0;
    float leg_peak=0,wheel_peak=0,gyro_peak=0;
    bool poll(int64_t t){
        if(phase!=running)return Gate::poll(t);
        if(!feedback_current(t,last))return trip("feedback_timeout",t);
#ifdef GO2W_INSERT
        if(t-started>=46000*ms || writes>=23000)return trip("time_limit",t);
#else
        if(t-started>=16000*ms || writes>=8000)return trip("time_limit",t);
#endif
        if(t-(sent?sent:started)>=20*ms)return trip("writer_timeout",t);
        if(!sent && t-started>5*ms)return trip("start_gap",t);
        if(writes-matched>=expected.size())return trip("missing_echo",t);
        return true;
    }
    bool sample(const Low& a,int64_t t){
        if(phase==latched)return false;
        const auto& pad=a.wireless_remote();
        unsigned key=pad[2]+256*pad[3];
        if((key&stop)==stop)return trip("L2+B",t);
        if(!poll(t))return false;
        State v;
        for(int i=0;i<16;++i){
            const auto& j=a.motor_state()[i];
            if(j.mode()!=1 || !std::isfinite(j.tau_est()) || j.temperature()>=60)
                return trip("motor",t);
            v.q[i]=j.q();v.dq[i]=j.dq();
        }
        const auto& imu=a.imu_state();
        const auto& q=imu.quaternion();
        float n=0;
        for(float x:q)n+=x*x;
        if(!(std::abs(n-1)<.01f))return trip("orientation",t);
        v.tilt2=q[1]*q[1]+q[2]*q[2];
        for(float x:imu.gyroscope())v.gyro+=x*x;
        v.gyro=std::sqrt(v.gyro);
#ifdef GO2W_INSERT
        const bool driving=planner.stage==Planner::moving && planner.have && !planner.parked;
        if(!valid(v,driving?Motion::policy:Motion::supported))return trip("motion",t);
#else
        if(!valid(v))return trip("motion",t);
#endif
        if(phase!=running){
            if(!folded(v)||!quiet(v))return trip("folded_start_required",t);
            if(!Gate::sample(a,t))return false;
        }else{
            if(pad[0]!=0x55||pad[1]!=0x51)return trip("pad_lost",t);
#ifdef GO2W_INSERT
            if(key && key!=l2 && key!=f1)return trip("key_override",t);
#else
            if(key && key!=l2)return trip("key_override",t);
#endif
            float axes[5];std::memcpy(axes,pad.data()+4,sizeof axes);
            for(int i=0;i<5;++i)
                if(!(std::abs(axes[i])<=((key==l2 && i==3)?1.f:.08f)))return trip("axis",t);
            if(a.bms_state().soc()<20||a.bms_state().soc()>100)return trip("battery",t);
            if(a.tick()<tick)return trip("tick_reversal",t);
            if(a.tick()==tick)return keys==key || trip("ambiguous_key",t);
#ifdef GO2W_INSERT
            if(!planner.button(key,t))return trip("unexpected_f1",t);
#endif
            last=t;tick=a.tick();keys=key;
        }
        if(last==t)measured=v;
#ifdef GO2W_INSERT
        if(last==t && !planner.observe(a,t))return trip("invalid_acc",t);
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
        else trip("unexpected_command",t);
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
        gyro_peak=std::max(gyro_peak,measured.gyro);
        packet.value.crc()=go2w::checksum(packet.bytes);
        expected[writes%expected.size()]=packet.value;
        if(sent)gap=std::max(gap,t-sent);
        sent=t;++writes;
        return true;
    }
};
}
