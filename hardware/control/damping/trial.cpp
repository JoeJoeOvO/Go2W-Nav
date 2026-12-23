// Deliberately separate from the planner and from the stand/locomotion bridge.
#include "gate.hpp"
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
using namespace passive;
using namespace unitree::robot;
using Sport=unitree_go::msg::dds_::SportModeState_;
using Clock=std::chrono::steady_clock;
using namespace std::chrono_literals;
int64_t now(){return std::chrono::duration_cast<std::chrono::nanoseconds>(
    Clock::now().time_since_epoch()).count();}
volatile sig_atomic_t abort_request=0;
void stop_request(int){abort_request=1;}
struct Monitor {
    Packet packet;
    std::mutex mutex;
    Gate g;
    int64_t last_cmd=0,last_status=0;
    int mode=-1,errs=0,ncmd=0,nsport=0,echo=0,ack=0;
    bool tracking=false;
    void low(const void* d){
        std::lock_guard<std::mutex> lock(mutex);
        auto t=now();
        if(tracking)g.sample(*static_cast<const Low*>(d),t);
    }
    void cmd(const void* d){
        std::lock_guard<std::mutex> lock(mutex);
        last_cmd=now();++ncmd;
        if(g.phase==Gate::running && *static_cast<const Cmd*>(d)==packet.value)++echo;
        else if(g.phase==Gate::waiting||g.phase==Gate::pressed||g.phase==Gate::running)
            g.trip("unexpected_command",last_cmd);
    }
    void status(const void* d){
        auto& a=*static_cast<const Sport*>(d);
        std::lock_guard<std::mutex> lock(mutex);
        last_status=now();++nsport;mode=a.mode();
        if(a.error_code())++errs;
        if(tracking && (a.error_code() || a.gait_type()!=0 || mode!=5 || g.phase>=Gate::waiting))
            g.trip("sport_changed",last_status);
    }
    bool safe(){
        std::lock_guard<std::mutex> lock(mutex);
        int64_t t=now();
        return !abort_request && !errs && g.poll(t) && g.recent(t);
    }
    void trip(const char* why){
        std::lock_guard<std::mutex> lock(mutex);
        g.trip(why,now());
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
int main(){
    auto f=ChannelFactory::Instance();
    f->Init(67,"lo");
    const std::string topic="rt/go2w_passive_isolated_check";
    auto ch=f->CreateRecvChannel<Cmd>(topic,[](const void* p){mon.cmd(p);});
    auto rd=reader(ch);
    if(writers(rd)!=0)return 1;
    {
        auto pub=f->CreateSendChannel<Cmd>(topic);
        dds_instance_handle_t own{};
        if(dds_get_instance_handle(writer(pub),&own)!=0)return 2;
        std::this_thread::sleep_for(100ms);
        if(!unique(rd,own))return 3;
        {std::lock_guard<std::mutex> lock(mon.mutex);mon.g.phase=Gate::running;}
        for(int i=0;i<50;++i){
            if(!pub->Write(mon.packet.value,0)) return 4;
            std::this_thread::sleep_for(2ms);
        }
        std::this_thread::sleep_for(50ms);
        std::lock_guard<std::mutex> lock(mon.mutex);
        if(mon.echo!=50)return 5;
    }
    std::this_thread::sleep_for(150ms);
    if(writers(rd)!=0)return 6;
    std::cout<<"loopback_only domain=67 private_topic echo=50 writer_0_1_0=pass\n";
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
        std::lock_guard<std::mutex> lock(mon.mutex);
        auto t=now();
        if(factory)return mon.mode==5 && mon.nsport>=6 && t-mon.last_cmd<20*ms
              && t-mon.last_status<150*ms && mon.g.phase==Gate::prior;
        return t-mon.last_cmd>=150*ms && t-mon.last_status>=150*ms;
    }
    int run(bool already_vacant){
        if(mode()!=(already_vacant?0:1) || !fresh(!already_vacant))return 10;
        {
            std::lock_guard<std::mutex> lock(mon.mutex);
            if(!mon.g.release(now()) || abort_request)return 10;
        }
        if(!already_vacant){
            int rc=service.ReleaseMode();
            std::cout<<"release_rc="<<rc<<"\n";
            if(rc!=0)return 11;
        }
        std::this_thread::sleep_for(300ms);
        for(int i=0;i<120 && !fresh(false);++i)std::this_thread::sleep_for(100ms);
        if(mode()!=0||!fresh(false))return 12;
        output=f->CreateSendChannel<Cmd>("rt/lowcmd");
        auto wr=writer(output);
        dds_instance_handle_t own{};
        if(dds_get_instance_handle(wr,&own)!=0||!own)return 13;
        std::this_thread::sleep_for(350ms);
        if(mode()!=0 || !mon.safe() || !unique(rd,own) ||
           dds_get_matched_subscriptions(wr,nullptr,0)<2)return 14;
        {
            std::lock_guard<std::mutex> lock(mon.mutex);
            if(!mon.g.arm(now()))return 15;
        }
        std::cout<<"WAIT_F1 time_limit_s=60 no_output_yet=1\n";
        int64_t due=now();
        for(;;){
            if(abort_request){mon.trip("host_stop");break;}
            bool sole=unique(rd,own) && dds_get_matched_subscriptions(wr,nullptr,0)>=2;
            bool send=false;
            {
                std::lock_guard<std::mutex> lock(mon.mutex);
                auto& g=mon.g;
                auto t=now();
                if(g.writes>0 && mon.echo==0 && t-g.started>20*ms)g.trip("missing_echo",t);
                if(g.writes && mon.echo>0 && t-mon.last_cmd>=20*ms)g.trip("echo_timeout",t);
                if(g.writes==0 && g.phase==Gate::running && t-g.started>5*ms)g.trip("start_gap",t);
                if(g.phase==Gate::running && g.writes>0 && t<due){
                    if(!sole)g.trip("writer_conflict",t);
                    g.poll(t);
                }else send=g.allow(t,sole);
                if(g.phase==Gate::latched)break;
            }
            if(send){
                if(abort_request){mon.trip("host_stop");break;}
                // Serialized feedback handler latches stop. No queue or resends.
                if(!output->Write(mon.packet.value,0)){mon.trip("write_failed");break;}
                {std::lock_guard<std::mutex> lock(mon.mutex);++mon.ack;due=mon.g.sent+2*ms;}
            }
            std::this_thread::sleep_for(250us);
        }
        output.reset();
        std::this_thread::sleep_for(300ms);
        std::lock_guard<std::mutex> lock(mon.mutex);
        auto& g=mon.g;
        std::cout<<"stop="<<g.reason<<" written="<<mon.ack<<" matching_echo="<<mon.echo
                 <<" last_write_to_stop_ms="<<(g.sent?(g.halt-g.sent)/1e6:-1)
                 <<" active_ms="<<(g.started?(g.halt-g.started)/1e6:0)
                 <<" writers_after="<<writers(rd)<<"\n";
        return std::string(g.reason)=="L2+B" && mon.ack>0 && mon.echo==mon.ack && writers(rd)==0?0:16;
    }
    int restore(){
        int v=mode();
        if(v==0){
            int rc=7002;
            for(int i=0;i<3 && rc==7002;++i){
                if(i)std::this_thread::sleep_for(std::chrono::seconds(i));
                if(!fresh(false)||mode()!=0||!fresh(false))return 21;
                rc=service.SelectMode("ai-w");
                std::cout<<"restore_rc="<<rc<<"\n";
            }
            if(rc!=0)return 22;
        }else if(v!=1)return 20;
        int last=-1;
        auto start=now();
        for(int i=0;i<160;++i){
            std::this_thread::sleep_for(100ms);
            std::lock_guard<std::mutex> lock(mon.mutex);
            if(mon.mode!=last){
                std::cout<<"status_ms="<<(now()-start)/ms<<" mode="<<mon.mode<<"\n";
                last=mon.mode;
            }
        }
        const int final=mode();
        std::lock_guard<std::mutex> lock(mon.mutex);
        std::cout<<"last_mode="<<mon.mode<<" errors="<<mon.errs<<" cmds="<<mon.ncmd<<" statuses="<<mon.nsport<<"\n";
        return final==1 && writers(rd)==1 && now()-mon.last_status<150*ms &&
            now()-mon.last_cmd<20*ms && !mon.errs?0:23;
    }
};
int main(int argc,char** argv)try {
    if(argc!=2 || !isatty(STDIN_FILENO))return 2;
    std::string action=argv[1];
    if(action!="damping-only" && action!="restore-only" && action!="preflight" &&
       action!="from-vacant")return 2;
    std::cout<<std::unitbuf;
    std::signal(SIGINT,stop_request);std::signal(SIGTERM,stop_request);std::signal(SIGHUP,stop_request);
    std::signal(SIGPIPE,SIG_IGN);
    ChannelFactory::Instance()->Init(0,"eth0");
    System sys;
    std::this_thread::sleep_for(900ms);
    {std::lock_guard<std::mutex> lock(mon.mutex);mon.tracking=true;}
    std::this_thread::sleep_for(1200ms);
    if(action=="preflight"){
        int v=sys.mode();
        std::lock_guard<std::mutex> lock(mon.mutex);
        std::cout<<"mode="<<mon.mode<<" cmds="<<mon.ncmd<<" sport="<<mon.nsport
                 <<" gate="<<mon.g.reason<<"\n";
        return v==1 && mon.mode==5 && mon.g.phase==Gate::prior?0:3;
    }
    int rc=action=="restore-only"?sys.restore():sys.run(action=="from-vacant");
    sys.output.reset();
    std::lock_guard<std::mutex> lock(mon.mutex);
    std::cout<<"exit="<<rc<<" gate="<<mon.g.reason<<"\n";
    return rc;
}catch(...){std::cerr<<"exception: session terminated\n";return 40;}
#endif
