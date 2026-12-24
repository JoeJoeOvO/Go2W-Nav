// In-memory feedback timing tests. No robot client, threads or transport.
#define GO2W_INSERT
#include "fixture.hpp"
#include "remote.hpp"
#include <cassert>
#include <iostream>
using namespace rig;

struct GestureRig {
    RemoteRequest r;
    Low a=fixture();
    int64_t t=1000*ms;
    bool feed(unsigned k,RemoteIssue context={}){
        a.wireless_remote()[2]=k&255;
        a.wireless_remote()[3]=k>>8;
        ++a.tick();t+=2*ms;
        return r.sample(a,t,context);
    }
    void repeat(unsigned k,int n){
        for(int i=0;i<n;i++)assert(feed(k));
    }
    void tap(){
        repeat(0,510);repeat(f1,50);repeat(0,100);
        assert(!r.approved && r.tapped && r.tap_ms==100);
    }
    void confirm(){
        tap();repeat(f1,1000); // 1998 ms elapsed since the first pressed sample
        assert(!r.approved && r.gap_ms==200);
        assert(feed(f1) && r.confirmed(t) && r.key==f1 && r.hold_ms==2000);
    }
};

static void remote_checks(){
    // Both gesture consumers accept fresh sequences after arbitrarily long idle.
    for(int minutes:{11,90}){
        GestureRig x;
        x.repeat(0,550);
        x.t+=int64_t(minutes)*60000*ms;
        assert(x.r.check_time(x.t));
        x.tap();x.repeat(f1|1,100);x.repeat(f1,1100);
        assert(!x.r.approved && !x.r.blocked && x.r.issue.code==316);
        x.confirm();
    }
    for(int scenario=0;scenario<10;scenario++){
        GestureRig x;
        switch(scenario){
            case 0:x.repeat(0,510);x.repeat(f1,3000);assert(x.r.issue.code==311);break;
            case 1:x.tap();x.repeat(0,1501);assert(x.r.issue.code==313);break;
            case 2:x.tap();x.repeat(f1,999);x.repeat(0,1);assert(x.r.issue.code==315);break;
            case 3:x.repeat(f1,2000);assert(x.r.issue.code==310);break;
            case 4:x.repeat(0,510);x.repeat(f1,10);x.repeat(0,1);assert(x.r.issue.code==314);break;
            case 5:x.repeat(0,510);x.repeat(f1,50);x.repeat(0,20);x.repeat(f1,50);
                assert(x.r.issue.code==312);break;
            case 6:x.tap();x.repeat(f1,50);x.repeat(0,1);assert(x.r.issue.code==315);break;
            case 7:x.repeat(0,510);x.repeat(f1,50);x.repeat(0,1501);x.repeat(f1,2000);break;
            case 8:assert(x.feed(f1,{342,"not_factory_folded"}));x.repeat(f1,2000);break;
            case 9:x.repeat(0,510);x.repeat(f1,50);x.repeat(0,100);x.repeat(f1,999);
                assert(x.feed(0) && x.r.hold_ms==1998);break;
        }
        assert(!x.r.blocked && !x.r.approved);
        x.confirm(); // timing errors never authorize or terminate the session
        auto edge=x.r.approved;
        x.repeat(f1,120);
        assert(x.r.approved==edge && x.r.confirmed(x.t));
        assert(x.feed(0) && x.r.confirmed(x.t));
        assert(!x.r.confirmed(x.t+6*ms));
        assert(!x.feed(f1) && x.r.issue.code==326);
    }
    for(int scenario=0;scenario<15;scenario++){
        GestureRig x;
        x.tap();x.repeat(f1,400);
        int expected=0;
        switch(scenario){
            case 0:assert(!x.feed(f1|stop));expected=320;break;
            case 1:assert(!x.feed(f1,{343,"gait_active"}));expected=343;break;
            case 2:x.a.wireless_remote()[0]=0;assert(!x.feed(f1));expected=330;break;
            case 3:x.a.motor_state()[2].q()=-1.6f;assert(!x.feed(f1));expected=333;break;
            case 4:x.t+=18*ms;assert(!x.feed(f1));expected=323;break;
            case 5:--x.a.tick();assert(!x.feed(0));expected=324;break;
            case 6:x.t-=4*ms;assert(!x.feed(f1));expected=321;break;
            case 7:{
                float axis=.5f;std::memcpy(x.a.wireless_remote().data()+4,&axis,4);
                assert(!x.feed(f1));expected=331;break;
            }
            case 8:x.a.motor_state()[0].mode()=0;assert(!x.feed(f1|1));expected=335;break;
            case 9:x.a.bms_state().soc()=9;assert(!x.feed(f1));expected=334;break;
            case 10:x.a.tick()-=2;assert(!x.feed(f1));expected=322;break;
            case 11:
                x.repeat(f1,851); // 2000 ms to confirm, then 500 ms for the consumer
                assert(x.r.confirmed(x.t) && !x.feed(f1));expected=325;break;
            case 12:x.a.motor_state()[0].mode()=0;assert(!x.feed(f1));expected=335;break;
            case 13:x.a.imu_state().quaternion()[0]=0;assert(!x.feed(f1));expected=336;break;
            case 14:assert(!x.r.check_time(x.t+20*ms));expected=323;break;
        }
        assert(x.r.blocked && !x.r.confirmed(x.t) && !x.feed(0) && x.r.issue.code==expected);
    }
    std::cout<<"tap-hold timing and first veto: 25 scenarios OK\n";
    Guard g;
    g.phase=Guard::latched;g.cycle.phase=Cycle::done;g.reason="cycle_complete";
    g.planner.stage=Planner::returning;g.planner.parked=true;
    g.writes=g.matched=7000;
    assert(!normal_remote_finish(g,0)); // no second F1
    g.planner.have=true;
    assert(normal_remote_finish(g,0) && !normal_remote_finish(g,16));
    g.hard_fault=true;assert(!normal_remote_finish(g,0));
    g.hard_fault=false;g.settle_attempted=true;assert(!normal_remote_finish(g,0));
    g.settle_attempted=false;g.reason="missed_scan";assert(!normal_remote_finish(g,0));
}

static void rise_key_checks(){
    for(int scenario=0;scenario<10;++scenario){
        Guard g;
        RiseKey key;
        auto a=fixture();
        int64_t t=1000*ms;
        auto feed=[&](unsigned k,bool fresh=true){
            a.wireless_remote()[2]=k&255;
            a.wireless_remote()[3]=k>>8;
            if(fresh)++a.tick();
            t+=2*ms;
            return key.sample(g,a,t);
        };
        assert(feed(0));
        assert(feed(f1) && feed(0) && g.phase==Gate::prior && key.ignored==1);
        assert(g.release(t));
        assert(feed(f1) && g.phase==Gate::vacant && key.ignored==2);
        if(scenario==1){assert(!feed(f1|stop) && g.hard_fault);continue;}
        if(scenario==2){assert(!feed(f1|1) && !std::strcmp(g.reason,"key_override"));continue;}
        if(scenario==3){
            float axis=.5f;
            std::memcpy(a.wireless_remote().data()+4,&axis,4);
            assert(!feed(f1) && !std::strcmp(g.reason,"axis"));continue;
        }
        if(scenario==4){t+=18*ms;assert(!feed(f1) && !std::strcmp(g.reason,"feedback_timeout"));continue;}
        if(scenario==5){a.wireless_remote()[0]=0;assert(!feed(f1));continue;}
        if(scenario==6){a.motor_state()[2].q()=-1.5f;assert(!feed(f1));continue;}
        if(scenario==7){
            assert(feed(0) && g.arm(t));
            for(int i=0;i<249;++i)assert(feed(0));
            // A fresh press at 500 ms is accepted. Its release is not masked.
            assert(feed(f1) && g.phase==Gate::pressed);
            assert(!feed(0) && !std::strcmp(g.reason,"short_key"));continue;
        }
        assert(g.arm(t));
        if(scenario==8){
            assert(feed(0));
            for(int i=0;i<247;++i)assert(feed(0));
            assert(feed(f1) && key.ignored==3); // first edge at 498 ms
        }
        for(int i=0;i<1000;++i){
            assert(feed(f1) && g.phase==Gate::waiting && !g.next(t,true));
        }
        assert(feed(0,false) && key.discarded); // duplicate tick cannot rearm
        assert(feed(f1) && g.phase==Gate::waiting && !g.writes && !g.started);
        if(scenario==9){
            while(t-g.ready<59998*ms)assert(feed(f1));
            assert(!feed(f1) && !std::strcmp(g.reason,"arm_timeout"));continue;
        }
        assert(feed(0) && !key.discarded && g.phase==Gate::waiting && !g.started);
        for(int i=0;i<50;++i)assert(feed(f1) && g.phase==Gate::pressed);
        assert(feed(0) && g.phase==Gate::running && g.started==t);
        assert(!feed(f1) && !std::strcmp(g.reason,"unexpected_f1"));
    }
    std::cout<<"remote early F1: 10 scenarios OK\n";
}

static void site_rise_checks(){
    for(int scenario=0;scenario<10;++scenario){
        GestureRig x;
        x.confirm();
        auto& site=x.r;
        auto& a=x.a;
        auto& t=x.t;
        auto pad=[&](unsigned k){
            a.wireless_remote()[2]=k&255;
            a.wireless_remote()[3]=k>>8;
            ++a.tick();t+=2*ms;
        };
        Guard g;
        RiseKey key;
        g.planner.remote_loop=true;
        key.approved_rise=site.approved;
        key.discarded=site.key==f1;
        g.last=site.last;g.tick=site.tick;
        for(int i=0;i<1100;++i){
            pad(f1);
            assert(key.sample(g,a,t) && !g.started && !key.ignored);
        }
        assert(g.release(t));
        pad(f1);
        assert(key.sample(g,a,t) && g.arm(t));
        auto step=[&](unsigned k,bool sole=true){
            pad(k);
            follow(a,g);
            if(!key.sample(g,a,t))return false;
            auto& p=g.planner;
            if(scenario!=4)p.pulse=p.grid=p.arrival=t;
            if(!key.begin_if_ready(g,t,sole))return false;
            if(g.next(t,sole))g.echo(g.packet.value,t);
            return g.phase!=Gate::latched;
        };
        if(scenario==1){assert(!step(stop) && g.hard_fault && !g.writes);continue;}
        if(scenario==2){assert(!step(0,false) && !g.writes);continue;}
        if(scenario==3){t+=18*ms;assert(!step(0) && !g.writes);continue;}
        if(scenario==4){assert(!step(0) && !g.writes);continue;}
        if(scenario==5){
            while(t-site.approved<19998*ms)assert(step(f1));
            assert(!step(0) && !g.writes);continue;
        }
        for(int i=0;i<310;++i)assert(step(i==100?1:f1) && !g.started);
        for(int i=0;i<250;++i)assert(step(0) && !g.writes);
        assert(step(0) && g.started==t && g.writes==1);
        if(scenario==6){assert(!step(f1|stop) && g.hard_fault);continue;}
        for(int i=0;i<3400;++i)assert(step(i>2000?f1:0));
        assert(g.planner.stage==Planner::ready && !g.planner.edge && !g.planner.steps);
        assert(step(0) && g.planner.stage==Planner::ready && !g.planner.edge);
        if(scenario==7){
            for(int i=0;i<8000;++i)assert(step(0));
            assert(g.planner.stage==Planner::ready && !g.planner.have);
        }
        if(scenario==8){
            for(int i=0;i<50;++i)assert(step(f1));
            assert(step(f1|1) && !g.planner.edge);
            for(int i=0;i<50;++i)assert(step(f1));
            assert(step(0) && g.planner.stage==Planner::ready);
            assert(step(f1) && step(0) && g.planner.stage==Planner::ready);
            float trigger=.8f;
            std::memcpy(a.wireless_remote().data()+16,&trigger,4);
            assert(step(l2|f1));
            std::memset(a.wireless_remote().data()+16,0,4);
            assert(step(f1) && step(0) && g.planner.stage==Planner::ready);
            for(int i=0;i<800;++i)assert(step(f1));
            assert(step(0) && g.planner.stage==Planner::ready);
        }
        for(int i=0;i<50;++i)assert(step(f1) && g.planner.stage==Planner::ready);
        assert(step(0) && g.planner.stage==Planner::moving && g.planner.go==t);
    }
    std::cout<<"remote-rise: 10 scenarios OK\n";
}

struct Run {
    Guard g;
    Low a=fixture();
    int64_t t=1000*ms;
    Run(){
        assert(g.sample(a,t)&&g.release(t)&&g.arm(t));
        for(int i=1;i<=300;i++){
            t+=2*ms;
            a.wireless_remote()[2]=i>250?f1:0;
            assert(sample(t)&&!send(t));
        }
        a.wireless_remote()[2]=0;
        for(int i=0;i<=3100;i++){
            t+=2*ms;
            follow(a,g);
            assert(sample(t)&&send(t));
        }
        assert(g.planner.stage==Planner::ready && g.planner.at_stand(g.measured));
    }
    bool sample(int64_t now){
        ++a.tick();
        return g.sample(a,now);
    }
    bool send(int64_t now){
        auto& p=g.planner;
        p.pulse=p.grid=p.arrival=now;
        if(!g.next(now,true))return false;
        assert(g.packet.value.crc()==go2w::checksum(g.packet.bytes));
        g.echo(g.packet.value,now);
        assert(g.matched==g.writes);
        return true;
    }
    void stopped(const char* reason){
        assert(g.phase==Guard::latched && std::string(g.reason)==reason);
        assert(!sample(t+60*ms) && !send(t+60*ms));
    }
};

static void motion_checks(){
    // The first rejected sample must survive fresh feedback during damping.
    Run r;
    auto& p=r.g.planner;
    p.stage=Planner::moving;p.base=r.t;p.issued_arrival=r.t;
    p.pending=true;p.token=1;p.deadline=r.t+20*ms;
    Vec target{};
    for(int i=0;i<12;++i)target[i]=stand[i%3];
    assert(p.accept(r.t,p.token,target.data(),false,1));
    assert(r.send(r.t+2*ms));
    r.a.motor_state()[12].dq()=-30.f;
    assert(r.sample(r.t+4*ms)); // flat walking admits equality
    p.pending=true;p.token=2;
    assert(p.accept(r.t+5*ms,p.token,target.data(),false,2)); // not written yet
    r.a.motor_state()[12].dq()=-30.12f;
    r.a.motor_state()[14].dq()=35.f;
    assert(!r.sample(r.t+6*ms));
    auto& detail=r.g.motion;
    assert(std::string(r.g.reason)=="motion" && !r.g.hard_fault);
    assert(detail.tick==r.a.tick() && detail.mono_ns==r.t+6*ms);
    assert(detail.issue.motor==12 && detail.issue.value==30.12f && detail.issue.limit==30.f);
    assert(detail.state.dq[12]==-30.12f && detail.state.dq[14]==35.f && r.g.measured.dq[12]==-30.f);
    auto line=detail.describe();
    assert(line.find("code=wheel_speed motor=FR_wheel sdk=12")!=std::string::npos);
    assert(line.find("op=gt limit=30 unit=rad/s skill=Gait step=1 mode=flat_policy stage=moving")!=std::string::npos);
    assert(line.find("previous_feedback_age_ms=2 latest_grid_age_ms=4 unmatched_echoes=0")!=std::string::npos);
    assert(r.g.begin_settling(r.t+6*ms));
    ++r.a.tick();r.a.motor_state()[12].dq()=r.a.motor_state()[14].dq()=0;
    assert(r.g.sample_settling(r.a,r.t+8*ms));
    assert(detail.describe()==line);

    for(int i=0;i<7;++i){
        Run u;
        auto& im=u.a.imu_state();
        switch(i){
            case 0:im.gyroscope()[2]=-1.3f;break;
            case 1:im.quaternion()[0]=std::sqrt(.96f);im.quaternion()[1]=.2f;break;
            case 2:u.a.motor_state()[5].dq()=4.f;break;
            case 3:u.a.motor_state()[15].dq()=-8.f;break;
            case 4:u.a.motor_state()[8].q()=-2.73f;break;
            case 5:u.a.motor_state()[9].q()=.95f;break;
            case 6:u.a.motor_state()[0].dq()=9.f;u.a.wireless_remote()[2]=stop&255;
                   u.a.wireless_remote()[3]=stop>>8;break;
        }
        assert(!u.sample(u.t+2*ms));
        if(i==6){
            assert(std::string(u.g.reason)=="L2+B" && u.g.motion.describe().empty());
            continue;
        }
        constexpr const char* codes[]={"gyro","tilt","leg_speed","wheel_speed","joint_low","joint_high"};
        constexpr int indices[]={-1,-1,5,15,8,9};
        const auto& rec=u.g.motion;
        assert(std::string(rec.issue.code)==codes[i] && rec.issue.motor==indices[i]);
        assert(rec.mode==Motion::supported && !rec.skill);
        if(i==1)assert(rec.describe().find("limit_deg=")!=std::string::npos);
    }
    State s{};
    for(int i=0;i<12;++i)s.q[i]=stand[i%3];
    for(Motion m:{Motion::flat_policy,Motion::policy}){
        MotionIssue issue;
        s.gyro=m==Motion::policy?14.f:4.f;
        assert(!valid(s,m,&issue) && issue.limit==s.gyro);
        s.gyro=0;s.tilt2=m==Motion::policy?.36f:.067f;
        assert(!valid(s,m,&issue) && issue.limit==s.tilt2);
        s.tilt2=0;
        for(int j=0;j<16;++j){
            const float limit=(j<12 && j%3==2?20.f:30.f)*(m==Motion::policy?(j<12?2.2f:4.f):1.f);
            s.dq[j]=-limit;
            assert(valid(s,m));
            s.dq[j]-=.01f;
            assert(!valid(s,m,&issue) && issue.motor==j && issue.limit==limit);
            s.dq[j]=0;
        }
    }
}

static void battery_checks(){
    for(int soc:{0,9,10,19,20,100,101,255}){
        const bool ok=soc>=10 && soc<=100;
        Guard prior;
        auto a=fixture();
        a.bms_state().soc()=soc;
        assert(prior.sample(a,1000*ms)==ok);
        if(!ok)assert(std::string(prior.reason)=="battery");
        GestureRig handoff;
        handoff.a.bms_state().soc()=soc;
        if(ok)handoff.confirm();
        else assert(handoff.feed(f1) && handoff.r.issue.code==334 && !handoff.r.approved);
        Run stand;
        stand.a.bms_state().soc()=soc;
        stand.t+=2*ms;
        assert(stand.sample(stand.t)==ok);
        if(ok)assert(stand.send(stand.t));
        else {
            stand.stopped("battery");
            assert(stand.g.hard_fault && !stand.g.begin_settling(stand.t));
        }
        Run damping;
        auto& g=damping.g;
        g.trip("missed_scan",damping.t);
        assert(g.begin_settling(damping.t));
        damping.a.bms_state().soc()=soc;
        ++damping.a.tick();
        assert(g.sample_settling(damping.a,damping.t+2*ms)==ok);
        assert(g.settling==ok);
        if(!ok)assert(g.hard_fault && std::string(g.settle_reason)=="battery");
    }
    std::cout<<"SOC 10..100 preflight, gestures, ready, damping OK\n";
}

static void ready_window_checks(){
    for(int scenario=0;scenario<8;++scenario){
        Run r;
        auto& g=r.g;
        auto& p=g.planner;
        assert(!p.remote_loop && g.max_session_ns()==60000*ms);
        p.remote_loop=true;
        RiseKey remote;
        remote.approved_rise=g.started;
        auto tick=[&](unsigned key){
            r.t+=2*ms;
            follow(r.a,g);
            ++r.a.tick();
            r.a.wireless_remote()[2]=key&255;
            r.a.wireless_remote()[3]=key>>8;
            return remote.sample(g,r.a,r.t) && r.send(r.t);
        };
        // Cross the former 300 s ready, 345 s session, 390 s sensor and 600 s idle marks.
        const auto trigger=p.arm+(scenario==0?610000:17500)*ms;
        while(r.t<trigger-100*ms)assert(tick(0) && p.stage==Planner::ready);
        assert(!p.steps && !p.parked && g.writes==g.matched);
        if(scenario==1){
            assert(!tick(stop|f1|1) && g.hard_fault);
            r.stopped("L2+B");continue;
        }
        if(scenario==2){
            assert(!remote.sample(g,r.a,r.t+20*ms));
            r.stopped("feedback_timeout");continue;
        }
        if(scenario==3){
            r.a.wireless_remote()[0]=0;
            assert(!tick(1) && g.hard_fault);
            r.stopped("pad_lost");continue;
        }
        if(scenario==4){
            r.a.bms_state().soc()=9;
            assert(!tick(1) && g.hard_fault);
            r.stopped("battery");continue;
        }
        if(scenario==5){
            // A changing button on a duplicate tick cannot release a valid tap.
            for(int i=0;i<30;++i)assert(tick(f1));
            r.a.wireless_remote()[2]=0;
            assert(remote.sample(g,r.a,r.t+ms) && g.last==r.t);
            assert(tick(0) && p.stage==Planner::ready && !p.edge);
            float axis=.5f;
            std::memcpy(r.a.wireless_remote().data()+4,&axis,4);
            assert(!tick(1));r.stopped("axis");continue;
        }
        for(int i=0;i<49;++i)assert(tick(f1));
        assert(tick(0) && p.stage==Planner::moving && p.go==trigger);
        const auto budget=g.max_session_ns();
        Vec target{};
        for(int i=0;i<12;++i)target[i]=stand[i%3];
        while(r.t<p.base+11998*ms){
            const unsigned buttons[]={1,f1,0,f1|1,l2,0,0x8000};
            assert(tick(buttons[g.writes%7]) && g.max_session_ns()==budget);
            if(p.pending)assert(p.accept(r.t+ms,p.token,target.data(),false));
            if(scenario==6 && p.steps>5)break;
            if(scenario==7 && p.steps>5){
                while(!p.pending)assert(tick(f1));
                assert(p.accept(r.t+ms,p.token,nullptr,true));
                break;
            }
        }
        if(scenario==6){
            assert(!tick(f1|stop) && g.hard_fault);
            r.stopped("L2+B");continue;
        }
        if(scenario==7){
            // Holding or combining F1 throughout descent must never queue a handback.
            while(tick(g.writes%2?f1:(1|f1)))assert(r.t<p.base+12500*ms);
            r.stopped("cycle_complete");
            assert(normal_remote_finish(g,0) && !p.edge);
            continue;
        }
        assert(!tick(0) && r.t-p.base==12000*ms);
        r.stopped("walk_limit");
    }
    std::cout<<"remote ready >600s, invalid presses, 12s walk limit, stop, timeout OK\n";
}

int main(){
    motion_checks();
    battery_checks();
    ready_window_checks();
    remote_checks();
    rise_key_checks();
    site_rise_checks();
    // A fast first grid followed by slower ones must not set an early 50 Hz
    // epoch. In the missing-frame case the scan watchdog must still fire.
    for(bool missing:{false,true}){
        Run r;
        auto& g=r.g;
        auto& p=g.planner;
        const auto closure=r.t+2*ms-70*ms;
        p.stage=Planner::requested;
        p.go=r.t;
        Vec target{};
        for(int i=0;i<12;++i)target[i]=stand[i%3];
        for(int i=70;i<=294;i+=2){
            const auto t=closure+i*ms;
            follow(r.a,g);
            assert(r.sample(t));
            p.pulse=t;
            const int frame=i>=284 && !missing?2:i>=176?1:0;
            p.arrival=closure+frame*100*ms;
            p.grid=p.arrival+(frame==0?70:frame==1?76:84)*ms;
            if(missing && i==294){
                assert(!g.next(t,true));
                assert(p.steps==10 && !p.pending && p.last_scan_age==194*ms);
                r.stopped("missed_scan");
                break;
            }
            assert(g.next(t,true));
            g.echo(g.packet.value,t);
            assert(p.base==closure+70*ms && p.phase_delay==20*ms);
            if(i<90)assert(!p.pending && !p.token && !p.source && !p.deadline);
            if(p.pending){
                assert(i==90+20*int(p.steps));
                assert(p.source==t && p.deadline==t+20*ms);
                if(p.steps%5==0)assert(p.issued_arrival==t-90*ms);
                assert(p.accept(t+ms,p.token,target.data(),false));
            }
        }
        if(!missing)assert(p.steps==11 && p.peak_scan_age==90*ms);
    }
    for(int64_t age:{165*ms-1,165*ms}){
        Run r;
        auto& p=r.g.planner;
        const auto t=r.t+4*ms;
        p.stage=Planner::moving;p.base=t-104*ms;p.steps=5;
        p.pulse=t;p.arrival=t-age;p.grid=t-80*ms;
        p.previous_stamp=p.grid-100*ms;
        assert(r.sample(t));
        if(age==165*ms){
            assert(!r.g.next(t,true) && !p.pending);
            r.stopped("missed_scan");
        }else{
            assert(r.g.next(t,true) && p.pending && p.issued_arrival==t-age);
        }
    }
    {
        Run r;
        auto& p=r.g.planner;
        p.stage=Planner::requested;p.go=r.t;
        for(int i=2;i<=6;i+=2){
            const auto t=r.t+i*ms;
            assert(r.sample(t));
            p.pulse=t;
            p.grid=t-(i==2?12:1)*ms;
            p.arrival=t-(i==2?94:i==4?95:80)*ms;
            assert(r.g.next(t,true));
            r.g.echo(r.g.packet.value,t);
            if(i<6)assert(p.stage==Planner::requested);
        }
        assert(p.stage==Planner::moving && !p.pending);
        // A new stop edge during the alignment hold still latches immediately.
        r.a.wireless_remote()[2]=32;r.a.wireless_remote()[3]=2;
        assert(!r.sample(r.t+8*ms));
        r.stopped("L2+B");
    }
    {
        Run r;
        auto& g=r.g;
        assert(!g.walk_samples);
        g.planner.stage=Planner::moving;
        g.planner.base=r.t;
        assert(r.sample(r.t+2*ms));
        assert(g.sample(r.a,r.t+4*ms)); // repeated tick
        assert(r.sample(r.t+11*ms));
        assert(r.sample(r.t+13*ms));
        assert(g.walk_samples==3 && g.walk_max_gap==9*ms && g.walk_peak_at==11*ms);
        g.planner.parked=true;
        assert(r.sample(r.t+19*ms)); // before the independent 20 ms writer limit
        assert(g.walk_samples==3 && g.walk_max_gap==9*ms);
    }
    {
        Run r;
        r.g.planner.stage=Planner::moving;
        r.g.planner.base=r.t;
        assert(r.sample(r.t+2*ms));
        assert(!r.sample(r.t+22*ms));
        r.stopped("feedback_timeout");
        assert(r.g.walk_samples==1 && r.g.halt-r.g.last==20*ms);
    }
    for(int64_t age:{5*ms,5*ms+1,6*ms,8*ms,8*ms+80000,10*ms,15*ms,20*ms-1,20*ms,50*ms}){
        Run r;
        auto& g=r.g;
        const auto previous=g.packet.value;
        for(int64_t d=2*ms;d<age && d<20*ms;d+=2*ms){
            assert(g.sample(r.a,r.t+d)); // duplicate tick
            assert(r.send(r.t+d) && g.packet.value==previous);
            assert(g.last==r.t && g.planner.steps==0);
        }
        if(age>=20*ms){
            assert(!r.send(r.t+age));
            r.stopped("feedback_timeout");
        }else{
            assert(r.sample(r.t+age));
            assert(r.send(r.t+age+2*ms));
            assert(g.phase==Guard::running && g.last==r.t+age);
        }
    }
    {
        Run r;
        // Synthetic 6.26458 ms age, with the recorded 2.26458 ms write gap.
        assert(r.send(r.t+4*ms));
        assert(r.send(r.t+6264580));
        assert(r.g.peak_feedback_age==6264580 && r.g.last==r.t);
        assert(r.sample(r.t+8080000)&&r.send(r.t+9*ms));
        assert(!r.sample(r.t+28080000)); // a late arrival cannot hide a timeout
        r.stopped("feedback_timeout");
    }
    {
        Run r;
        r.a.wireless_remote()[2]=32;
        r.a.wireless_remote()[3]=2;
        assert(!r.g.sample(r.a,r.t+6*ms)); // stop even on duplicate tick
        r.stopped("L2+B");
    }
    {
        Run r;
        assert(!r.g.next(r.t+6*ms,false));
        r.stopped("ownership");
    }
    {
        Run r;
        // Fresh feedback cannot mask a stalled writer.
        assert(r.sample(r.t+10*ms));
        assert(!r.send(r.t+20*ms));
        r.stopped("writer_timeout");
    }
    {
        Run r;
        // The normal wait timer keeps running without a fresh tick.
        r.g.planner.arm=r.t-14999*ms;
        assert(r.send(r.t+6*ms) && r.g.planner.stage==Planner::returning);
        assert(r.send(r.t+8*ms) && r.g.planner.descent.prev==4102.);
        assert(r.g.last==r.t);
    }
    for(int64_t age:{5*ms-1,5*ms,5*ms+1,6*ms,8080000L,10*ms,15*ms,20*ms-1}){
        Run r;
        auto& p=r.g.planner;
        p.stage=Planner::moving;p.have=true;p.base=r.t+age-20*ms;p.steps=1;
        for(int i=0;i<12;i++)p.target[i]=stand[i%3];
        p.target[12]=1.f;
        auto count=r.g.writes;
        // The inference request is on time even when feedback predates it.
        assert(r.send(r.t+age) && r.g.writes==count+1);
        assert(p.pending && p.token==1 && p.source==r.t && p.deadline==r.t+20*ms);
        assert(r.g.packet.value.motor_cmd()[12].dq()==1.f);
        auto next=p.target;
        next[12]=2.f;
        assert(p.accept(r.t+age,p.token,next.data(),false));
        if(age<=15*ms){
            assert(r.send(r.t+age+2*ms) && r.g.last==r.t);
            assert(r.g.packet.value.motor_cmd()[12].dq()==2.f);
        }
        assert(!r.send(r.t+20*ms));
        r.stopped("feedback_timeout");
    }
    {
        Run r;
        auto& p=r.g.planner;
        p.stage=Planner::moving;p.base=r.t+6*ms;
        assert(r.send(r.t+6*ms) && p.pending);
        assert(r.sample(r.t+8*ms) && r.send(r.t+8*ms));
        assert(p.deadline==r.t+20*ms && !r.send(r.t+20*ms));
        r.stopped("inference_timeout");
    }
    {
        Run r;
        // 5 ms of scheduler lateness is independent of feedback age.
        auto& p=r.g.planner;
        p.stage=Planner::moving;p.base=r.t+3*ms;
        assert(r.sample(r.t+8*ms) && !r.send(r.t+8*ms));
        r.stopped("missed_step");
    }
    std::cout<<"continuous feedback use <20 ms, deadlines, stop, ownership OK\n";
    return 0;
}
