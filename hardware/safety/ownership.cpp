// Observe command traffic between two mode queries. Never act on observations.
#include <unitree/robot/b2/motion_switcher/motion_switcher_api.hpp>
#include <unitree/robot/b2/motion_switcher/motion_switcher_client.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>
#include <unitree/robot/internal/internal_idl_decl/Request_.hpp>
#include <unitree/idl/go2/LowCmd_.hpp>
#include <unitree/idl/go2/SportModeState_.hpp>
#include <array>
#include <chrono>
#include <iostream>
#include <map>
#include <mutex>
#include <thread>

using namespace unitree::robot;
using namespace unitree_go::msg::dds_;
using RequestMsg=unitree_api::msg::dds_::Request_;
using Clock=std::chrono::steady_clock;

int main(int argc,char** argv) {
    if(argc!=2 || std::string(argv[1])!="--ownership") return 2;
    static_assert(b2::MOTION_SWITCHER_API_ID_CHECK_MODE == 1001,"SDK mismatch");
    std::mutex lock;
    Clock::time_point start{};
    bool enabled=false;
    std::array<int,8> counts{};
    std::map<int64_t,int> sport_ids,mode_ids;
    int rest=0,other=0;
    ChannelFactory::Instance()->Init(0,"eth0");
    ChannelSubscriber<LowCmd_> low("rt/lowcmd");
    ChannelSubscriber<SportModeState_> state("rt/lf/sportmodestate");
    ChannelSubscriber<RequestMsg> sport("rt/api/sport/request");
    ChannelSubscriber<RequestMsg> mode("rt/api/motion_switcher/request");
    auto second=[&](){
        if(!enabled) return -1;
        auto dt=std::chrono::duration_cast<std::chrono::seconds>(Clock::now()-start).count();
        return dt>=0 && dt<8 ? int(dt) : -1;
    };
    low.InitChannel([&](const void*){
        std::lock_guard<std::mutex> guard(lock);
        int k=second();
        if(k>=0) ++counts[k];
    });
    state.InitChannel([&](const void* data){
        std::lock_guard<std::mutex> guard(lock);
        if(second()<0) return;
        const auto& m=*static_cast<const SportModeState_*>(data);
        if(m.mode()==5 && m.gait_type()==0 && !m.error_code()) ++rest;
        else ++other;
    });
    auto count=[&](const void* data,std::map<int64_t,int>& ids){
        std::lock_guard<std::mutex> guard(lock);
        if(second()>=0) ++ids[static_cast<const RequestMsg*>(data)->header().identity().api_id()];
    };
    sport.InitChannel([&](const void* data){ count(data,sport_ids); });
    mode.InitChannel([&](const void* data){ count(data,mode_ids); });
    b2::MotionSwitcherClient client;
    client.SetTimeout(1.f);
    client.Init();
    auto check=[&](const char* when){
        std::string form,name;
        int rc=client.CheckMode(form,name);
        std::cout<<when<<" rc="<<rc<<" form="<<form<<" name="<<name<<std::endl;
        return rc==0 && form=="1" && name=="ai-w";
    };
    std::this_thread::sleep_for(std::chrono::seconds(1));
    bool before=check("before");
    std::this_thread::sleep_for(std::chrono::milliseconds(250));
    {
        std::lock_guard<std::mutex> guard(lock);
        start=Clock::now();
        enabled=true;
    }
    std::this_thread::sleep_until(start+std::chrono::seconds(8));
    {
        std::lock_guard<std::mutex> guard(lock);
        enabled=false;
    }
    bool after=check("after");
    mode.CloseChannel(); sport.CloseChannel(); state.CloseChannel(); low.CloseChannel();
    std::lock_guard<std::mutex> guard(lock);
    std::cout<<"lowcmd_per_second";
    bool empty=false;
    for(auto n:counts){ std::cout<<" "<<n; empty|=(n==0); }
    std::cout<<" rest="<<rest<<" other="<<other<<"\n";
    auto show=[](const char* label,const std::map<int64_t,int>& ids){
        std::cout<<label;
        if(ids.empty()) std::cout<<" none_observed";
        for(auto pair:ids) std::cout<<" api="<<pair.first<<" count="<<pair.second;
        std::cout<<"\n";
    };
    show("sport_requests",sport_ids);
    show("mode_requests",mode_ids);
    std::cout<<"observation_only exclusive_access=unverified\n";
    return before && after && !empty && rest>0 && !other ? 0 : 3;
}
