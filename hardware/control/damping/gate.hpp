#pragma once
#include <unitree/idl/go2/LowCmd_.hpp>
#include <unitree/idl/go2/LowState_.hpp>
#include "../handoff/session.hpp"
#include <algorithm>
#include <new>

namespace passive {
using Low=unitree_go::msg::dds_::LowState_;
using go2w::Cmd;
constexpr int64_t ms=1000000;
constexpr unsigned f1=64, l2=32, stop=0x220;
constexpr int64_t duration=3000*ms;
// Project SOC gate only. The battery management system is independent.
constexpr unsigned min_soc_percent=10;
inline bool battery_ok(const Low& a){
    const unsigned soc=a.bms_state().soc();
    return soc>=min_soc_percent && soc<=100;
}

struct Packet {
    alignas(Cmd) unsigned char bytes[sizeof(Cmd)]{};
    Cmd& value;
    Packet():value(*new(bytes) Cmd{}) {
        value.head()[0]=0xfe; value.head()[1]=0xef; value.level_flag()=0xff;
        for(int i=0;i<20;++i){
            auto& j=value.motor_cmd()[i];
            j.mode()=1; j.kp()=j.tau()=0;
            j.q()=i<16 ? 0.f : 2.146e9f;
            j.dq()=i<16 ? 0.f : 16000.f;
            j.kd()=i<16 ? 3.f : 0.f;
        }
        value.crc()=go2w::checksum(bytes);
    }
    Packet(const Packet&)=delete;
};

// Single-use. All times are monotonic nanoseconds. No transition out of latched.
struct Gate {
    enum Phase { prior, vacant, waiting, pressed, running, latched } phase=prior;
    int64_t last=0,ready=0,edge=0,started=0,sent=0,halt=0;
    unsigned tick=0,keys=0;
    uint64_t writes=0;
    const char* reason="none";
    bool trip(const char* why,int64_t t){
        if(phase!=latched){phase=latched;reason=why;halt=t;}
        return false;
    }
    bool recent(int64_t t)const{return last && t>=last && t-last<=5*ms;}
    bool poll(int64_t t){
        if(phase==latched)return false;
        if(last && (t<last || t-last>=20*ms)) return trip("feedback_timeout",t);
        if(phase==running){
            if(t-started>=duration || writes>=1500)return trip("time_limit",t);
            if(t-(sent?sent:started)>=20*ms)return trip("writer_timeout",t);
        }
        if(phase==pressed && t-edge>1500*ms)return trip("held_key",t);
        if((phase==waiting || phase==pressed) && t-ready>=60000*ms)return trip("arm_timeout",t);
        return true;
    }
    bool sample(const Low& a,int64_t t){
        if(phase==latched)return false;
        auto& r=a.wireless_remote();
        const unsigned k=r[2]+256*r[3];
        if((k&stop)==stop)return trip("L2+B",t);
        if(!poll(t))return false;
        if(r[0]!=0x55 || r[1]!=0x51)return trip("pad_lost",t);
        if(k && !(k==f1 && (phase==waiting || phase==pressed))
             && !(k==l2 && phase==running))return trip("key_override",t);
        float axes[5];std::memcpy(axes,r.data()+4,20);
        for(int i=0;i<5;++i)
            if(!std::isfinite(axes[i]) || std::abs(axes[i])>((i==3 && k==l2)?1.f:.08f))
                return trip("axis",t);
        if(last && a.tick()<tick)return trip("tick_reversal",t);
        if(last && a.tick()==tick){
            if(keys!=k)return trip("ambiguous_key",t);
            return true;
        }
        if(!battery_ok(a))return trip("battery",t);
        const auto& q=a.imu_state().quaternion();
        double norm=0;
        for(float x:q)norm+=x*x;
        if(!std::isfinite(norm)||std::abs(norm-1)>.01||q[1]*q[1]+q[2]*q[2]>.067)
            return trip("orientation",t);
        for(float v:a.imu_state().gyroscope())
            if(!std::isfinite(v)||std::abs(v)>.2f)return trip("rotation",t);
        for(int i=0;i<16;++i){
            const auto& j=a.motor_state()[i];
            if(j.mode()!=1 || !std::isfinite(j.q()) || !std::isfinite(j.dq()) ||
                !std::isfinite(j.tau_est()) || j.temperature()>=60 ||
                std::abs(j.dq())>.4f)return trip("motor",t);
            if(i<12 && i%3==2 && j.q()>-2.35f)return trip("not_folded",t);
        }
        if(phase==waiting && k==f1){
            if(t-ready<500*ms)return trip("early_key",t);
            edge=t;phase=pressed;
        }else if(phase==pressed && !k){
            if(t-edge<40*ms)return trip("short_key",t);
            phase=running;started=t;
        }
        tick=a.tick();keys=k;last=t;
        return true;
    }
    bool release(int64_t t){
        if(phase!=prior || !recent(t) || keys)return trip("release_guard",t);
        phase=vacant;return true;
    }
    bool arm(int64_t t){
        if(phase!=vacant || !recent(t) || keys)return trip("arm_guard",t);
        phase=waiting;ready=t;return true;
    }
    bool allow(int64_t t,bool unique){
        if(!poll(t))return false;
        if(!unique)return trip("writer_conflict",t);
        if(phase!=running)return false;
        if(!recent(t))return trip("stale_state",t);
        if(sent && t-sent<1900000)return false;
        sent=t;++writes;return true;
    }
};
}
