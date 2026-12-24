#pragma once
// Optional insertion into the proven supported cycle. Caller holds Monitor::mutex.
// No DDS, RPC, pad driver or writer here. All outgoing frames use Guard::next.
#include "cycle.hpp"
#include "../damping/gate.hpp"
namespace rig {
using namespace passive;
struct Feedback {
    int64_t mono,tick;
    uint8_t mode[16];
    float q[16],dq[16],quat[4],gyro[3],acc[3];
};
static_assert(sizeof(Feedback)==200);

struct Planner {
    static constexpr int64_t normal_wait=15000*ms;
    // Only enabled by the attended loop. The standalone simulation retains its deadline.
    bool remote_loop=false,wait_release=false;
    uint64_t ignored_presses=0;
    int64_t extra_ready_ns=0;
    int64_t session_limit()const{return 60000*ms+extra_ready_ns;}
    enum Stage { rising, ready, requested, moving, returning } stage=rising;
    Feedback sample{},issued_sample{};
    State initial{};
    Cycle descent;
    Vec target{};
    int64_t arm=0,edge=0,go=0,base=0,finish=0,grid=0,arrival=0,pulse=0;
    // Use Orin monotonic scan closure, never the lidar clock or the Python poll time.
    int64_t peak_grid_delay=0,phase_delay=0,last_scan_age=0,peak_scan_age=0;
    int64_t source=0,deadline=0,previous_stamp=0,issued_grid=0,issued_arrival=0;
    unsigned steps=0,token=0;
    unsigned accepted_skill=0; // Diagnostic only, paired with target.
    bool pending=false,have=false,parked=false,parkour_mode=false;
    const char* reason="planner";
    bool veto(const char* s){reason=s;return false;}
    bool configure(bool enable_parkour){
        if(stage!=rising || steps!=0 || pending || have)return false;
        parkour_mode=enable_parkour;
        return true;
    }
    bool fresh(int64_t t)const{
        return grid && grid<=t && arrival>0 && arrival<=grid && t-arrival<200*ms &&
               pulse && pulse<=t && t-pulse<20*ms;
    }
    bool observe(const Low& a,int64_t t){
        sample.mono=t;sample.tick=a.tick();
        for(int i=0;i<16;++i){
            sample.mode[i]=a.motor_state()[i].mode();
            sample.q[i]=a.motor_state()[i].q();sample.dq[i]=a.motor_state()[i].dq();
        }
        const auto& im=a.imu_state();
        std::copy_n(im.quaternion().begin(),4,sample.quat);
        std::copy_n(im.gyroscope().begin(),3,sample.gyro);
        std::copy_n(im.accelerometer().begin(),3,sample.acc);
        for(float v:sample.acc)if(!std::isfinite(v))return false;
        return true;
    }
    void discard_press(){
        if(!wait_release)++ignored_presses;
        edge=0;wait_release=true;
    }
    bool button(unsigned key,int64_t t){
        if(remote_loop){
            // Never turn a chord, repeated tick or held/early key into a release
            // event or a fresh F1. Re-arm only after a new all-up sample.
            if(!key){
                if(!wait_release && edge && stage==ready && t-edge>=40*ms && t-edge<=1500*ms){
                    stage=requested;go=t;
                }else if(edge)++ignored_presses;
                edge=0;wait_release=false;
            }else if(wait_release || key!=f1 || stage!=ready || t-arm<500*ms ||
                     (edge && t-edge>1500*ms)){
                discard_press();
            }else if(!edge)edge=t;
            return true;
        }
        if(key==f1){
            if(stage!=ready || t-arm<500*ms)return false;
            if(!edge)edge=t;
            return t-edge<=1500*ms;
        }
        if(edge){
            if(key || t-edge<40*ms || t-edge>1500*ms)return false;
            stage=requested;go=t;edge=0;
        }
        return true;
    }
    bool at_stand(const State& s)const{
        if(!quiet(s)||s.tilt2>=.008f)return false;
        for(int i=0;i<12;++i)if(std::abs(s.q[i]-stand[i%3])>=.30f)return false;
        return true;
    }
    bool accept(int64_t t,unsigned id,const float* values,bool stopped,unsigned skill=0){
        if(!pending || stage!=moving || id!=token || t>=deadline || !fresh(t))return false;
        if((steps%5==0) && (issued_arrival<=0 || t-issued_arrival>=185*ms))return false;
        if(stopped){
            if(!have || values)return false;
            parked=true;
        }else{
            if(!values)return false;
            for(int i=0;i<16;++i){
                float x=values[i];
                if(!std::isfinite(x))return false;
                if(!parkour_mode && i<12){
                    float old=have?target[i]:stand[i%3];
                    if(std::abs(x-old)>(i%3==2?.4f:.6f))return false;
                }
                target[i]=x;
            }
            accepted_skill=skill;
            have=true;
        }
        pending=false;++steps;
        return true;
    }
    bool drive(const State& s,Ref& r){
        // In default flat-trial mode (!parkour_mode), enforce full per-tick PD torque & speed envelope.
        // In explicit parkour_mode, enforce physical joint/wheel target bounds and encoder sanity while FOC saturates torque.
        for(int i=0;i<16;++i){
            bool wheel=i>=12,calf=!wheel&&i%3==2,hip=!wheel&&i%3==0;
            const double vmax=policy_speed_limit(i),v1=calf?11:15;
            float x=target[i];
            if(wheel){
                if(std::abs(x)>vmax)return veto("wheel_target");
            }else{
                constexpr double rad=3.141592653589793/180.;
                const double margin=parkour_mode?.18:0.;
                double lo=rad*(hip?-60.0001335:calf?-155.9992218:i<6?-90.:-30.0000668);
                double hi=rad*(hip?60.0001335:calf?-48.0001068:i<6?200.0023651:260.0025024);
                if(x<lo||x>hi||s.q[i]<lo-margin||s.q[i]>hi+margin)return veto("leg_target");
            }
            r.kp[i]=wheel?0.f:40.f;r.kd[i]=wheel?.5f:1.f;r.q[i]=x;
            if(!parkour_mode){
                double tau=wheel?.5*(double(x)-s.dq[i]):40.*(double(x)-s.q[i])-s.dq[i];
                double bound=tau*s.dq[i]>0?(wheel?18:calf?31.5:21):(calf?35:23.5);
                if(std::abs(s.dq[i])>vmax || std::abs(tau)>bound*std::min(1.,(vmax-std::abs(s.dq[i]))/(vmax-v1)))
                    return veto("motor_envelope");
            }else{
                if(std::abs(s.dq[i])>(wheel?4.0:2.2)*vmax)return veto("motor_envelope");
            }
        }
        return true;
    }
    bool step(int64_t t,int64_t start,const State& s,Ref& r,Cycle& cycle){
        if(!fresh(t))return veto("sensor_or_worker_stale");
        if(stage==rising || stage==ready || stage==requested)
            peak_grid_delay=std::max(peak_grid_delay,grid-arrival);
        if(stage==rising){
            if(!cycle.step(double(t-start)/ms,s,r))return veto(cycle.reason);
            if(cycle.phase==Cycle::settle)initial=s;
            if(t-start>=6000*ms){
                if(cycle.phase!=Cycle::hold || cycle.since<0 || cycle.prev-cycle.since<500 || !at_stand(s))
                    return veto("unstable_stand");
                stage=ready;arm=t;
            }
            return true;
        }
        if(stage==ready || stage==requested){
            if(!at_stand(s))return veto("lost_stance");
            if(stage==ready){
                // Exclude only verified ready time. Freeze the allowance on departure.
                // Faults, handshakes, walking, braking and descent cannot extend it.
                if(remote_loop)extra_ready_ns=t-arm;
                else if(t-arm>=normal_wait && !edge)parked=true;
            }
            if(stage==requested && t-go>500*ms)return veto("no_start_scan");
            if(stage==requested && t-grid<12*ms && t-arrival<95*ms){
                stage=moving;base=t;
                // Lock the 50 Hz epoch once. Reserve one skill period for OCC jitter,
                // leaving 5 ms of scheduler margin inside the 95 ms start limit.
                // Keep base (walk budget) and every sensor timestamp unchanged.
                const auto phase=std::min(90*ms,peak_grid_delay+20*ms);
                phase_delay=std::max<int64_t>(0,phase-(t-arrival));
            }
        }
        if(stage==moving && !parked){
            const int64_t walk_budget=parkour_mode?25000*ms:12000*ms;
            // Keep the original 12.5 s reserve for parking and descent.
            if(t-base>=walk_budget || t-start>=session_limit()-12500*ms)return veto("walk_limit");
            if(pending && t>=deadline)return veto("inference_timeout");
            const auto due=base+phase_delay+steps*20*ms;
            // During alignment keep writing the existing stand reference. No
            // feedback snapshot, inference token or deadline is taken early.
            if(!steps && !pending && phase_delay){
                if(!at_stand(s))return veto("lost_stance");
                if(t-go>500*ms || t-arrival>=95*ms)return veto("no_start_scan");
            }
            if(!pending && t>=due){
                if(t-due>=5*ms)return veto("missed_step");
                if(!feedback_current(t,sample.mono))return veto("feedback_timeout");
                if(steps%5==0)last_scan_age=t-arrival;
                if(steps%5==0 && (grid<=previous_stamp || t-arrival>=165*ms)){
                    if(t-due>3*ms)return veto("missed_scan");
                }else{
                    if(steps%5==0){
                        previous_stamp=grid;
                        peak_scan_age=std::max(peak_scan_age,last_scan_age);
                    }
                    issued_sample=sample;
                    issued_grid=grid;
                    issued_arrival=arrival;
                    source=sample.mono;
                    deadline=std::min(due+20*ms,source+feedback_timeout_ns);
                    pending=true;++token;
                }
            }
            if(have)return drive(s,r);
        }
        if(parked && stage!=returning){
            if(!at_stand(s))return veto("parking_not_quiet");
            if(have){
                for(int i=0;i<16;++i)
                    if(std::abs(target[i]-(i<12?stand[i%3]:0.f))>.01f)return veto("nonzero_park");
            }
            stage=returning;finish=t;
            if(!descent.begin_parked(initial,s,r))return veto(descent.reason);
        }else if(stage==returning){
            if(!descent.step(4100.+double(t-finish)/ms,s,r)){
                cycle=descent;
                return veto(descent.reason);
            }
        }else{
            for(int i=0;i<12;++i){
                r.q[i]=stand[i%3];r.kp[i]=i%3?80:60;r.kd[i]=i%3?4:5;
                if(std::abs(r.kp[i]*(r.q[i]-s.q[i])-r.kd[i]*s.dq[i])>(i%3==2?30:20))
                    return veto("hold_tracking");
            }
        }
        return true;
    }
};
}
