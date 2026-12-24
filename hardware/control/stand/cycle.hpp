#pragma once
// One supported cycle. No walking, owner switching or automatic restart.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace rig {
// Active feedback age is independent of the writer and policy schedules.
constexpr int64_t feedback_timeout_ns=20'000'000;
inline bool feedback_current(int64_t now,int64_t stamp){
    return stamp>0 && stamp<=now && now-stamp<feedback_timeout_ns;
}
using Vec=std::array<float,16>;
struct State { Vec q{},dq{}; float gyro=0, tilt2=0; };
struct Ref { Vec q{},kp{},kd{}; Ref(){kd.fill(3);} };
constexpr float tuck[]={0,1.36f,-2.65f}, stand[]={0,.8f,-1.5f};
inline float ramp(double u){
    double t=std::clamp(u,0.,1.);
    return float(t*t*t*(10+t*(-15+6*t)));
}
inline bool folded(const State& s){
    for(int j=0;j<4;++j){
        float h=s.q[3*j]*(j%2?1:-1);
        if(!(h>=.30f && h<=.85f && s.q[3*j+1]>1.10f && s.q[3*j+1]<1.55f &&
             s.q[3*j+2]<=-2.35f && s.q[3*j+2]>=-2.71f))return false;
    }
    return true;
}
inline bool quiet(const State& s){
    for(float v:s.dq)if(!(std::abs(v)<=.4f))return false;
    return s.gyro<.15f;
}
enum class Motion { supported, flat_policy, policy };
// Device order: four hip/thigh/calf triples, then four wheels.
constexpr float policy_speed_limit(int i){
    return i<12 && i%3==2 ? 20.f : 30.f;
}
// First failing predicate, in the same order as the feedback gate. No formatting here.
struct MotionIssue {
    const char* code=nullptr;
    int motor=-1;
    float value=0,limit=0;
    const char* op=nullptr;
    const char* unit=nullptr;
};
inline bool valid(const State& s,Motion motion=Motion::supported,MotionIssue* issue=nullptr){
    auto reject=[&](const char* code,int i,float value,float limit,const char* op,const char* unit){
        if(issue)*issue={code,i,value,limit,op,unit};
        return false;
    };
    const bool parkour=motion==Motion::policy;
    const bool supported=!parkour && motion!=Motion::flat_policy;
    const float max_gyro=supported?1.3f:parkour?14.f:4.f;
    const float max_tilt2=supported?.030f:parkour?.36f:.067f;
    if(!(s.gyro>=0 && s.gyro<max_gyro))return reject("gyro",-1,s.gyro,max_gyro,"ge","rad/s");
    if(!(s.tilt2>=0 && s.tilt2<max_tilt2))return reject("tilt",-1,s.tilt2,max_tilt2,"ge","tilt2");
    constexpr float rad=3.14159265358979323846f/180.f;
    const float margin=parkour?.18f:0.f;
    for(int i=0;i<16;++i){
        const float a=s.q[i], speed=std::abs(s.dq[i]);
        // The LowState gate rejects non-finite motor fields as hard faults first.
        if(!std::isfinite(a) || !std::isfinite(speed))return false;
        const float mult=!parkour?1.f:(i>=12?4.f:2.2f);
        const float max_speed=supported?(i<12?4.f:8.f):mult*policy_speed_limit(i);
        if(supported?speed>=max_speed:speed>max_speed)
            return reject(i<12?"leg_speed":"wheel_speed",i,speed,max_speed,supported?"ge":"gt","rad/s");
        if(i<12){
            const bool hip=i%3==0, calf=i%3==2;
            const float lo=supported?(hip?-.94f:calf?-2.7226f:.35f):
                rad*(hip?-60.0001335f:calf?-155.9992218f:i<6?-90.f:-30.0000668f)-margin;
            const float hi=supported?(hip?.94f:calf?-1.1f:1.8f):
                rad*(hip?60.0001335f:calf?-48.0001068f:i<6?200.0023651f:260.0025024f)+margin;
            if(a<lo)return reject("joint_low",i,a,lo,"lt","rad");
            if(a>hi)return reject("joint_high",i,a,hi,"gt","rad");
        }
    }
    return true;
}

struct Cycle {
    enum Phase { settle, align, rise, hold, lower, rest, unload, passive, done, fault } phase=settle, last_active_phase=settle;
    const char* reason="none";
    double prev=-1,since=-1;
    Vec origin{};
    float peak_error=0, peak_pd=0;
    bool fail(const char* what){if(phase!=fault)last_active_phase=phase;phase=fault;reason=what;return false;}
    // Separate controller entry after parking. Re-observe the entire hold
    // interval with live feedback before using the common descent trajectory.
    bool begin_parked(const State& initial,const State& parked,Ref& ref){
        if(phase!=settle || prev>=0 || !valid(initial) || !quiet(initial) || !folded(initial)
           || !valid(parked) || !quiet(parked) || parked.tilt2>=.008f)
            return fail("parked_entry");
        for(int i=0;i<12;++i)
            if(std::abs(parked.q[i]-stand[i%3])>=.30f)return fail("parked_pose");
        origin=initial.q;
        phase=last_active_phase=hold;
        return step(4100,parked,ref);
    }
    // Elapsed monotonic milliseconds since the operator's start edge.
    bool step(double t,const State& s,Ref& r){
        r=Ref{};
        if(phase>=done)return false;
        if(!(t>=0 && t<=16000 &&
             (prev<0?(phase==hold?t==4100:t<=5):(t>prev && t-prev<20))))return fail("clock");
        prev=t;
        if(!valid(s))return fail("motion");
        if(phase==settle){
            if(!folded(s)||!quiet(s))return fail("initial");
            origin=s.q;
            if(t<600)return true;
        }
        const bool resting=quiet(s)&&folded(s);
        bool upright=quiet(s)&&s.tilt2<.008f;
        for(int i=0;i<12;++i)upright &= std::abs(s.q[i]-stand[i%3])<.30f;
        if(t<4100)phase=last_active_phase=(t<2100?align:rise);
        else if(t<6100){
            phase=last_active_phase=hold;
            if(!upright)since=-1;
            else if(since<0)since=t;
        }else if(t<13700){
            if(phase==hold && (!upright || since<0 || t-since<500))return fail("unstable_stand");
            phase=last_active_phase=lower;since=-1;
        }else{
            if(!resting)return fail("unstable_return");
            if(since<0)since=t;
            double dt=t-since;
            phase=last_active_phase=(dt<500?rest:dt<1300?unload:dt<1800?passive:done);
            if(phase==done){reason="cycle_complete";return false;}
            if(phase==passive)return true;
        }
        float a=ramp((t-600)/1500), b=ramp((t-2100)/2000)-ramp((t-6100)/2400);
        float c=.59f*ramp((t-8500)/1800)+.41f*ramp((t-10300)/3400);
        float u=phase==unload?ramp((t-since-500)/800):0;
        for(int i=0;i<12;++i){
            int k=i%3;
            float target=(1-a)*origin[i]+a*((1-b)*tuck[k]+b*stand[k]);
            target=(1-c)*target+c*origin[i];
            r.q[i]=(1-u)*target+u*s.q[i];
            r.kp[i]=k?80:60;r.kd[i]=k?4:5;
            float e=r.q[i]-s.q[i], pd=std::abs(r.kp[i]*e-r.kd[i]*s.dq[i]);
            peak_error=std::max(peak_error,std::abs(e));peak_pd=std::max(peak_pd,pd);
            if(std::abs(e)>.34f || pd>(k==2?30:20))return fail("tracking");
        }
        return true;
    }
};
}
