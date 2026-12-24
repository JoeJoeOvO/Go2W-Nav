// Default: one supported rise and return. GO2W_INSERT is a separate build.
#include "gate.hpp"
#ifdef GO2W_INSERT
#include "remote.hpp"
#include <cstdlib>
#include <cerrno>
#include <memory>
#endif
#include <unitree/idl/go2/SportModeState_.hpp>
#include <unitree/robot/b2/motion_switcher/motion_switcher_api.hpp>
#include <unitree/robot/b2/motion_switcher/motion_switcher_client.hpp>
#include <unitree/robot/channel/channel_factory.hpp>
#include <dds/dds.h>
#include <atomic>
#include <chrono>
#include <iostream>
#include <mutex>
#include <thread>
#include <csignal>
#include <unistd.h>
using namespace rig;
using namespace unitree::robot;
using Sport=unitree_go::msg::dds_::SportModeState_;
using Clock=std::chrono::steady_clock;
using namespace std::chrono_literals;
int64_t now(){return std::chrono::duration_cast<std::chrono::nanoseconds>(
    Clock::now().time_since_epoch()).count();}
volatile sig_atomic_t abort_request=0;
void stop_request(int){abort_request=1;}
struct Monitor {
    std::recursive_mutex mutex;
    Guard g;
    int64_t last_cmd=0,last_status=0;
    int mode=-1,errs=0;
    uint64_t ncmd=0,nsport=0,ack=0;
    bool tracking=false;
#ifdef GO2W_INSERT
    enum RemotePhase { off, transit, onsite, returning_control, verifying_factory, closed } remote=off;
    RemoteRequest take,handback;
    RiseKey rise_key;
    int gait=-1;
    int64_t site_until=0;
    RemoteIssue context_error(int64_t t,bool factory)const{
        if(abort_request)return {340,"host_stop"};
        if(errs)return {341,"sport_error"};
        if(factory){
            if(mode!=5)return {342,"not_factory_folded"};
            if(gait!=0)return {343,"gait_active"};
            if(nsport<6 || t-last_status>=150*ms)return {344,"sport_stale"};
            if(t-last_cmd>=20*ms)return {345,"factory_cmd_stale"};
        }else{
            if(t-last_cmd<150*ms)return {346,"unexpected_writer"};
            if(t-last_status<150*ms)return {347,"unexpected_sport"};
        }
        return {};
    }
#endif
    void low(const void* d){
        std::lock_guard<std::recursive_mutex> lock(mutex);
        auto t=now();
#ifdef GO2W_INSERT
        if(remote==verifying_factory){
            // Factory has the controls. A stop during its 16 s verification
            // must never be mistaken for permission to wait for another ride.
            const auto& pad=static_cast<const Low*>(d)->wireless_remote();
            if(((pad[2]+256*pad[3])&stop)==stop)handback.cancel({320,"L2+B"});
            return;
        }
        if(remote==transit || remote==returning_control){
            bool site=remote==transit;
            auto& request=site?take:handback;
            request.sample(*static_cast<const Low*>(d),t,context_error(t,site));
            return;
        }
#endif
        if(!tracking)return;
        if(g.settling)g.sample_settling(*static_cast<const Low*>(d),t);
#ifdef GO2W_INSERT
        else if(remote==onsite)rise_key.sample(g,*static_cast<const Low*>(d),t);
#endif
        else g.sample(*static_cast<const Low*>(d),t);
    }
    void cmd(const void* d){
        std::lock_guard<std::recursive_mutex> lock(mutex);
        last_cmd=now();++ncmd;
#ifdef GO2W_INSERT
        if(remote==returning_control)handback.cancel({346,"unexpected_writer"});
#endif
        g.echo(*static_cast<const Cmd*>(d),last_cmd);
    }
    void status(const void* d){
        auto& a=*static_cast<const Sport*>(d);
        std::lock_guard<std::recursive_mutex> lock(mutex);
        last_status=now();++nsport;mode=a.mode();
        if(a.error_code())++errs;
#ifdef GO2W_INSERT
        gait=a.gait_type();
        if(remote==returning_control)handback.cancel({347,"unexpected_sport"});
        if(remote==transit && take.engaged()){
            if(auto error=context_error(last_status,true))take.cancel(error);
        }
#endif
        if(tracking && (a.error_code() || a.gait_type()!=0 || mode!=5 || g.phase>=Gate::waiting)){
            if(g.settling)g.abort_settling("sport_changed");
            g.trip("sport_changed",last_status);
        }
    }
    bool safe(){
        std::lock_guard<std::recursive_mutex> lock(mutex);
        int64_t t=now();
        return !abort_request && !errs && g.poll(t) && g.recent(t);
    }
    bool stopped(){
        std::lock_guard<std::recursive_mutex> lock(mutex);
        return abort_request || errs || g.phase==Gate::latched;
    }
    bool write(const ChannelPtr<Cmd>& out,bool sole){
        std::lock_guard<std::recursive_mutex> lock(mutex);
        const auto t=now();
        if(abort_request)return g.mark_hard_fault("host_stop",t);
#ifdef GO2W_INSERT
        if(!g.planner.fresh(t))return g.trip("input_timeout",t);
        if(remote==onsite && !rise_key.begin_if_ready(g,t,sole))return false;
#endif
        if(g.writes>g.matched && t-(g.matched?last_cmd:g.started)>=20*ms)
            return g.trip("echo_timeout",t);
        if(g.next(t,sole)){
            if(abort_request || !out->Write(g.packet.value,0))
                return abort_request?g.mark_hard_fault("host_stop",now()):g.trip("write_failed",now());
            ++ack;
        }
        return g.phase!=Guard::latched;
    }
    void trip(const char* why){
        std::lock_guard<std::recursive_mutex> lock(mutex);
        const auto t=now();
        if(g.settling)g.abort_settling(why,t);
        g.trip(why,t);
    }
    bool begin_settling(){
        std::lock_guard<std::recursive_mutex> lock(mutex);
        if(abort_request || errs)return false;
        return g.begin_settling(now());
    }
    bool write_settling(const ChannelPtr<Cmd>& out,bool sole){
        std::lock_guard<std::recursive_mutex> lock(mutex);
        const auto t=now();
        if(abort_request || errs)
            return g.abort_settling(abort_request?"host_stop":"sport_error",t);
        if(g.writes>g.matched && t-(g.matched?last_cmd:g.settle_start)>=20*ms)
            return g.abort_settling("echo_timeout",t);
        bool do_write=false;
        if(!g.step_settling(t,sole,do_write))return false;
        if(do_write){
            if(abort_request || !out->Write(g.packet.value,0))
                return g.abort_settling(abort_request?"host_stop":"write_failed",now());
            ++ack;
        }
        return g.settling;
    }
};
static Monitor mon;
template<typename T> dds_entity_t reader(const ChannelPtr<T>& ch){
    return ch->GetReader()->GetNative().delegate()->get_ddsc_entity();
}
template<typename T> dds_entity_t writer(const ChannelPtr<T>& ch){
    return ch->GetWriter()->GetNative().delegate()->get_ddsc_entity();
}
int writers(dds_entity_t rd){return dds_get_matched_publications(rd,nullptr,0);}
bool unique(dds_entity_t rd,dds_instance_handle_t own){
    dds_instance_handle_t found[2]{};
    return dds_get_matched_publications(rd,found,2)==1 && found[0]==own;
}
#ifdef LOOPBACK_ONLY
#include "fixture.hpp"
int main(){
    auto f=ChannelFactory::Instance();
    f->Init(67,"lo");
    const std::string topic="rt/go2w_supported_isolated_check";
    auto ch=f->CreateRecvChannel<Cmd>(topic,[](const void* p){mon.cmd(p);});
    auto rd=reader(ch);
    if(writers(rd)!=0)return 1;
    auto pub=f->CreateSendChannel<Cmd>(topic);
    dds_instance_handle_t own{};
    if(dds_get_instance_handle(writer(pub),&own)!=0)return 2;
    std::this_thread::sleep_for(200ms);
    auto& g=mon.g;
    auto a=fixture();
    int64_t start=now();
    {
        std::lock_guard<std::recursive_mutex> lock(mon.mutex);
        if(!g.sample(a,start)||!g.release(start)||!g.arm(start))return 3;
    }
    int64_t next=start;
    for(;;){
        if(now()>=next){
            std::lock_guard<std::recursive_mutex> lock(mon.mutex);
            int64_t t=now();
            ++a.tick();
            a.wireless_remote()[2]=(t-start>=600*ms && t-start<750*ms)?f1:0;
            follow(a,g);
            g.sample(a,t);
            next=t+2*ms;
        }
        if(!mon.write(pub,unique(rd,own)))break;
        std::this_thread::sleep_for(250us);
    }
    pub.reset();
    std::this_thread::sleep_for(200ms);
    std::lock_guard<std::recursive_mutex> lock(mon.mutex);
    std::cout<<"loopback domain=67 private_topic reason="<<g.reason<<" writes="<<mon.ack
             <<" echo="<<g.matched<<" max_gap_ms="<<g.gap/1e6<<" writers_after="<<writers(rd)<<"\n";
    return g.cycle.phase==Cycle::done && mon.ack>6000 && g.matched==mon.ack && writers(rd)==0?0:4;
}
#else
struct System {
    ChannelFactory* f=ChannelFactory::Instance();
    ChannelPtr<Low> low;
    ChannelPtr<Sport> status;
    ChannelPtr<Cmd> readback,output;
    b2::MotionSwitcherClient service;
    dds_entity_t rd=0;
    System(){
        low=f->CreateRecvChannel<Low>("rt/lowstate",[](const void* d){mon.low(d);});
        status=f->CreateRecvChannel<Sport>("rt/lf/sportmodestate",[](const void* d){mon.status(d);});
        readback=f->CreateRecvChannel<Cmd>("rt/lowcmd",[](const void* d){mon.cmd(d);});
        rd=reader(readback);
        service.SetTimeout(3.f);
        service.Init();
    }
    int mode(){
        std::string form,name;
        int rc=service.CheckMode(form,name);
        std::cout<<"check="<<rc<<" form="<<form<<" name=["<<name<<"] writers="<<writers(rd)<<"\n";
        if(rc || form!="1")return -1;
        return name.empty()?0:name=="ai-w"?1:2;
    }
    bool fresh(bool factory){
        if(!mon.safe() || writers(rd)!=(factory?1:0))return false;
        std::lock_guard<std::recursive_mutex> lock(mon.mutex);
        auto t=now();
        if(factory)return mon.mode==5 && mon.nsport>=6 && t-mon.last_cmd<20*ms
              && t-mon.last_status<150*ms && mon.g.phase==Gate::prior;
        return t-mon.last_cmd>=150*ms && t-mon.last_status>=150*ms;
    }
    int run(){
        if(mode()!=1 || !fresh(true))return 10;
        {
            std::lock_guard<std::recursive_mutex> lock(mon.mutex);
            if(!mon.g.release(now()) || abort_request)return 10;
#ifdef GO2W_INSERT
            if(mon.remote!=Monitor::onsite || !mon.rise_key.approved_rise || now()>=mon.site_until)return 10;
            if(!mon.g.planner.fresh(now()))return 10;
#endif
        }
        {
            int rc=service.ReleaseMode();
            std::cout<<"release_rc="<<rc<<"\n";
            if(rc!=0)return 11;
        }
        for(int i=0;i<6 && !mon.stopped();++i)
            std::this_thread::sleep_for(50ms);
        for(int i=0;i<120 && !mon.stopped() && !fresh(false);++i)
            std::this_thread::sleep_for(100ms);
        if(mon.stopped() || mode()!=0 || !fresh(false))return 12;
        output=f->CreateSendChannel<Cmd>("rt/lowcmd");
        auto wr=writer(output);
        dds_instance_handle_t own{};
        if(dds_get_instance_handle(wr,&own)!=0||!own)return 13;
        for(int i=0;i<7 && !mon.stopped();++i)
            std::this_thread::sleep_for(50ms);
        if(mon.stopped() || mode()!=0 || !mon.safe() || !unique(rd,own) ||
           dds_get_matched_subscriptions(wr,nullptr,0)<2)return 14;
        {
            std::lock_guard<std::recursive_mutex> lock(mon.mutex);
            if(!mon.g.arm(now()))return 15;
        }
#ifdef GO2W_INSERT
        std::cout<<"SITE_RISE_ARMED neutral_ms=500\n";
#else
        std::cout<<"WAIT_F1 time_limit_s=60 no_output_yet=1\n";
#endif
        while(mon.write(output,unique(rd,own) && dds_get_matched_subscriptions(wr,nullptr,0)>=2))
            std::this_thread::sleep_for(250us);
        // Supervised 1.5 s viscous damping settle ONLY on whitelisted operational vetoes while elevated;
        // continues verifying fresh incrementing feedback, L2+B emergency stop, sole ownership, and per-packet echoes.
        if(mon.begin_settling()){
            while(mon.write_settling(output,unique(rd,own) && dds_get_matched_subscriptions(wr,nullptr,0)>=2))
                std::this_thread::sleep_for(250us);
        }
        output.reset();
        std::this_thread::sleep_for(300ms);
        std::lock_guard<std::recursive_mutex> lock(mon.mutex);
        auto& g=mon.g;
        const int64_t end_ns=g.final_stop>g.halt?g.final_stop:g.halt;
        std::cout<<"stop="<<g.reason<<" settle="<<g.settle_reason<<" settle_writes="<<g.settle_writes
                 <<" written="<<mon.ack<<" matching_echo="<<g.matched
                 <<" first_veto_ms="<<(g.started?(g.halt-g.started)/1e6:0)
                 <<" last_write_ms="<<(g.started && g.sent?(g.sent-g.started)/1e6:-1)
                 <<" last_write_to_stop_ms="<<(g.sent?(end_ns-g.sent)/1e6:-1)
                 <<" active_ms="<<(g.started?(end_ns-g.started)/1e6:0)
                 <<" phase="<<g.cycle.phase<<" max_gap_ms="<<g.gap/1e6
                 <<" peak_feedback_age_ms="<<g.peak_feedback_age/1e6
#ifdef GO2W_INSERT
                 <<" walk_samples="<<g.walk_samples
                 <<" walk_max_feedback_gap_ms="<<(g.walk_samples>=2?g.walk_max_gap/1e6:-1)
                 <<" walk_peak_at_ms="<<(g.walk_samples>=2?g.walk_peak_at/1e6:-1)
                 <<" phase_delay_ms="<<g.planner.phase_delay/1e6
                 <<" last_scan_check_ms="<<g.planner.last_scan_age/1e6
                 <<" peak_issued_scan_age_ms="<<g.planner.peak_scan_age/1e6
                 <<" stopped_in_walk="<<(g.planner.stage==Planner::moving && !g.planner.parked)
#endif
                 <<" last_feedback_to_stop_ms="<<(g.last && end_ns>=g.last?(end_ns-g.last)/1e6:-1)
                 <<" leg_dq="<<g.leg_peak<<" wheel_dq="<<g.wheel_peak<<" gyro="<<g.gyro_peak
                 <<" err="<<g.cycle.peak_error<<" pd="<<g.cycle.peak_pd
                 <<" writers_after="<<writers(rd)<<"\n";
        return g.cycle.phase==Cycle::done && mon.ack>6000 && g.matched==mon.ack && writers(rd)==0?0:16;
    }
};
#ifdef GO2W_INSERT
#include "insert_api.hpp"
#else
int main(int argc,char** argv)try {
    if(argc!=2 || !isatty(STDIN_FILENO))return 2;
    std::string action=argv[1];
    if(action!="preflight" && action!="supported-cycle-once")return 2;
    std::cout<<std::unitbuf;
    std::signal(SIGINT,stop_request);std::signal(SIGTERM,stop_request);std::signal(SIGHUP,stop_request);
    std::signal(SIGPIPE,SIG_IGN);
    ChannelFactory::Instance()->Init(0,"eth0");
    System sys;
    for(int i=0;i<18 && !mon.stopped();++i)
        std::this_thread::sleep_for(50ms);
    if(mon.stopped())return 3;
    {std::lock_guard<std::recursive_mutex> lock(mon.mutex);mon.tracking=true;}
    for(int i=0;i<24 && !mon.stopped();++i)
        std::this_thread::sleep_for(50ms);
    if(action=="preflight"){
        if(mon.stopped())return 3;
        int v=sys.mode();
        std::lock_guard<std::recursive_mutex> lock(mon.mutex);
        std::cout<<"mode="<<mon.mode<<" cmds="<<mon.ncmd<<" sport="<<mon.nsport
                 <<" gate="<<mon.g.reason<<"\n";
        return v==1 && mon.mode==5 && mon.g.phase==Gate::prior?0:3;
    }
    int rc=mon.stopped()?10:sys.run();
    sys.output.reset();
    std::lock_guard<std::recursive_mutex> lock(mon.mutex);
    if(mon.g.motion.issue.code)std::cout<<mon.g.motion.describe()<<"\n";
    std::cout<<"exit="<<rc<<" gate="<<mon.g.reason<<"\n";
    return rc;
}catch(...){std::cerr<<"exception: session terminated\n";return 40;}
#endif
#endif
