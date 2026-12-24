#pragma once
#include "gate.hpp"

namespace rig {
// Outside motor control only. Both directions require separate tap/hold
// sequences. Timing mistakes discard the gesture, safety faults latch.
struct RemoteIssue {
    int code;
    const char* reason;
    explicit operator bool()const{return code!=0;}
};
inline RemoteIssue remote_health(const char* why){
    if(!std::strcmp(why,"pad_lost"))return {330,why};
    if(!std::strcmp(why,"axis"))return {331,why};
    if(!std::strcmp(why,"key_override"))return {332,why};
    if(!std::strcmp(why,"folded_start_required") || !std::strcmp(why,"not_folded"))return {333,why};
    if(!std::strcmp(why,"battery"))return {334,why};
    if(!std::strcmp(why,"motor"))return {335,why};
    if(!std::strcmp(why,"orientation") || !std::strcmp(why,"invalid_acc"))return {336,why};
    return {337,why};
}

// Used only after testing L2+B on the original sample. Axis 3 is the
// analog L2 trigger, not a stick. Preserve invalid/out-of-range readings.
inline void clear_buttons(Low& copy,unsigned key){
    auto& pad=copy.wireless_remote();
    pad[2]=pad[3]=0;
    if(key&l2){
        float value;
        std::memcpy(&value,pad.data()+16,sizeof value);
        if(std::abs(value)<=1.f)std::memset(pad.data()+16,0,sizeof value);
    }
}

struct RemoteRequest {
    static constexpr int64_t hold_ns=2000*ms;
    int64_t neutral=0,down=0,tapped=0,approved=0,last=0;
    int64_t tap_ms=0,gap_ms=0,hold_ms=0;
    unsigned tick=0,key=0,events=0,reported=0;
    bool blocked=false;
    RemoteIssue issue{0,"idle"};

    bool engaged()const{return down || tapped || approved;}
    void note(RemoteIssue why){issue=why;++events;}
    bool cancel(RemoteIssue why){
        if(!blocked)note(why);
        blocked=true;return false;
    }
    bool reset(RemoteIssue why){
        note(why);
        neutral=down=tapped=0;
        return true;
    }
    bool confirmed(int64_t t)const{
        // The 500 ms limit is the consumer deadline after recognition.
        // No release edge or upper bound on how long F1 is held.
        return !blocked && approved && t>=approved && t-approved<=500*ms &&
               last && t>=last && t-last<=5*ms;
    }
    bool check_time(int64_t t){
        if(blocked)return false;
        if(!engaged())return true;
        if(t<last)return cancel({321,"clock_reversal"});
        if(t-last>=20*ms)return cancel({323,"feedback_timeout"});
        if(approved && t-approved>500*ms)return cancel({325,"confirmation_expired"});
        return true;
    }
    bool sample(const Low& a,int64_t t,RemoteIssue context={}){
        const auto& pad=a.wireless_remote();
        const unsigned k=pad[2]+256*pad[3];
        if(blocked)return false;
        if(down && t>=down){
            if(!tapped)tap_ms=(t-down)/ms;
            else if(!approved)hold_ms=(t-down)/ms;
        }
        if((k&stop)==stop)return cancel({320,"L2+B"});
        if(!check_time(t))return false;
        if(last && (t<last || t-last>=20*ms || a.tick()<tick)){
            if(engaged())return cancel({322,"tick_reversal"});
            last=neutral=0;
        }
        Low copy=a;
        // Stop was checked on the original bits. Ordinary buttons invalidate
        // the gesture, never mask a simultaneous feedback or ownership fault.
        clear_buttons(copy,k);
        Guard health;
        if(context || !health.sample(copy,t)){
            if(!context)context=remote_health(health.reason);
            if(engaged())return cancel(context);
            if(k==f1 && key!=f1)note(context);
            neutral=last=0;key=k;
            return true;
        }
        if(k && k!=f1){
            if(!approved && (down || tapped))reset({316,"other_key"});
            neutral=0;key=k;
            if(tick!=a.tick()){last=t;tick=a.tick();}
            return true;
        }
        if(last && tick==a.tick()){
            if(key!=k && key && key!=f1)return true;
            if(key!=k)return cancel({324,"ambiguous_key"});
            return true;
        }
        const unsigned before=key;
        tick=a.tick();last=t;key=k;
        if(approved){
            if(k && !before)return cancel({326,"new_press_after_confirmation"});
            return true;
        }
        if(tapped && !down && t-tapped>3000*ms){
            gap_ms=(t-tapped)/ms;
            return reset({313,"second_press_timeout"});
        }
        if(!down){
            if(!k){
                if(!neutral)neutral=t;
            }else if(!before){
                if(tapped){
                    gap_ms=(t-tapped)/ms;
                    if(t-tapped<100*ms)return reset({312,"gap_too_short"});
                    down=t;note({0,"holding"});
                }else{
                    tap_ms=gap_ms=hold_ms=0;
                    if(!neutral || t-neutral<1000*ms)return reset({310,"neutral_required"});
                    down=t;note({0,"tap_down"});
                }
                neutral=0;
            }
            return true;
        }
        if(!tapped){
            if(t-down>1500*ms)return reset({311,"tap_too_long"});
            if(!k){
                if(t-down<40*ms)return reset({314,"tap_too_short"});
                tapped=t;down=0;note({0,"tap_received"});
            }
        }else if(t-down>=hold_ns){
            approved=t;note({0,"confirmed"});
        }else if(!k)return reset({315,"hold_too_short"});
        return true;
    }
};

// A site request can authorize one rise, never the first walking step.
// Consume early F1 through its release, even across a change of stage.
struct RiseKey {
    bool discarded=false;
    unsigned ignored=0;
    int64_t approved_rise=0,neutral_since=0;

    bool begin_if_ready(Guard& g,int64_t t,bool sole){
        if(!approved_rise || g.phase!=Gate::waiting)return true;
        if(!sole || !g.poll(t) || g.writes || g.started || g.hard_fault ||
           t<approved_rise || t-approved_rise>=20000*ms || !g.planner.fresh(t))
            return g.trip("site_rise_cancelled",t);
        if(discarded || !neutral_since || t-neutral_since<500*ms)return true;
        if(!g.recent(t) || g.keys || !folded(g.measured) || !quiet(g.measured) ||
           g.planner.stage!=Planner::rising || g.planner.edge)
            return g.trip("site_rise_guard",t);
        g.phase=Gate::running;
        g.started=t;
        return true;
    }

    bool sample(Guard& g,const Low& a,int64_t t){
        const bool pre=g.phase==Gate::prior || g.phase==Gate::vacant || g.phase==Gate::waiting;
        if(!pre)return g.sample(a,t);
        const auto& pad=a.wireless_remote();
        const unsigned key=pad[2]+256*pad[3];
        if((key&stop)==stop)return g.sample(a,t);
        const bool early=approved_rise || g.phase!=Gate::waiting || t-g.ready<500*ms;
        if(key && (approved_rise || (key==f1 && (discarded || early)))){
            if(!discarded)++ignored;
            discarded=true;
            neutral_since=0;
            Low copy=a;
            clear_buttons(copy,key);
            return g.sample(copy,t);
        }
        const auto previous=g.last;
        if(!g.sample(a,t))return false;
        if(!key && g.last!=previous){
            discarded=false;
            if(approved_rise && g.phase==Gate::waiting && !neutral_since)neutral_since=t;
        }
        return true;
    }
};

inline bool normal_remote_finish(const Guard& g,int rc){
    return rc==0 && g.phase==Guard::latched && g.cycle.phase==Cycle::done &&
           !g.hard_fault && !g.settle_attempted && !std::strcmp(g.reason,"cycle_complete") &&
           g.planner.stage==Planner::returning && g.planner.parked && g.planner.have &&
           g.writes && g.matched==g.writes;
}
}
