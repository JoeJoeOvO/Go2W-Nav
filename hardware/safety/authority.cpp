// Read-only mode and optional service inventory. No actuator writer or mode changes.
#include <unitree/robot/go2/robot_state/robot_state_api.hpp>
#include <unitree/robot/go2/robot_state/robot_state_client.hpp>
#include <vector>
#include <cctype>
#include <unitree/robot/b2/motion_switcher/motion_switcher_api.hpp>
#include <unitree/robot/b2/motion_switcher/motion_switcher_client.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>
#include <unitree/idl/go2/LowCmd_.hpp>
#include <unitree/idl/go2/LowState_.hpp>
#include <unitree/idl/go2/SportModeState_.hpp>
#include <unitree/idl/go2/WirelessController_.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <mutex>
#include <thread>
using namespace unitree::robot;
using namespace unitree_go::msg::dds_;
using Clock = std::chrono::steady_clock;

struct Rate {
    Clock::time_point first{}, last{};
    double max_ms = 0.;
    unsigned n = 0;
    void add() {
        auto t = Clock::now();
        if (n++ == 0) first = t;
        else max_ms = std::max(max_ms, std::chrono::duration<double,std::milli>(t-last).count());
        last = t;
    }
    void show(const char *topic) const {
        std::cout << topic << " received=" << n;
        if (last > first) std::cout << " hz=" << (n-1)/std::chrono::duration<double>(last-first).count()
                                    << " max_ms=" << max_ms;
        std::cout << '\n';
    }
};

int main(int argc, char** argv) {
    static_assert(b2::MOTION_SWITCHER_API_ID_CHECK_MODE == 1001, "unexpected SDK");
    static_assert(go2::ROBOT_STATE_API_ID_SERVICE_LIST == 1003, "unexpected state SDK");
    const bool inventory=argc==2 && std::string(argv[1])=="--inventory";
    if (argc!=1 && !inventory) return 2;
    std::mutex mu;
    Rate cmd, state, remote, raw, sport;
    int battery=-1, mode=-1, gait=-1, error_samples=0;
    int pressed=0, invalid=0, changes=0, nonzero=0, raw_pressed=0, raw_invalid=0;
    float peak=0, raw_peak=0;
    std::array<uint8_t,40> previous{};
    ChannelFactory::Instance()->Init(0,"eth0");
    ChannelSubscriber<LowCmd_> c("rt/lowcmd");
    ChannelSubscriber<LowState_> s("rt/lowstate");
    ChannelSubscriber<WirelessController_> r("rt/wirelesscontroller");
    ChannelSubscriber<WirelessController_> w("rt/wirelesscontroller_unprocessed");
    ChannelSubscriber<SportModeState_> p("rt/lf/sportmodestate");
    c.InitChannel([&](const void*) {
        std::lock_guard<std::mutex> lock(mu);
        cmd.add();
    });
    s.InitChannel([&](const void* data) {
        std::lock_guard<std::mutex> lock(mu);
        const auto& m=*static_cast<const LowState_*>(data);
        if (state.n && previous!=m.wireless_remote()) ++changes;
        previous=m.wireless_remote();
        nonzero+=std::any_of(previous.begin(),previous.end(),[](uint8_t x){ return x!=0; });
        battery=m.bms_state().soc();
        state.add();
    });
    auto pad=[&](const void* data,Rate& rate,int& down,float& maximum,int& bad_count) {
        std::lock_guard<std::mutex> lock(mu);
        const auto& m=*static_cast<const WirelessController_*>(data);
        down+=m.keys()!=0;
        bool bad=false;
        for (float x : {m.lx(),m.ly(),m.rx(),m.ry()}) {
            if (!std::isfinite(x) || std::abs(x)>1.f) bad=true;
            else maximum=std::max(maximum,std::abs(x));
        }
        bad_count+=bad;
        rate.add();
    };
    r.InitChannel([&](const void* data){ pad(data,remote,pressed,peak,invalid); });
    w.InitChannel([&](const void* data){ pad(data,raw,raw_pressed,raw_peak,raw_invalid); });
    p.InitChannel([&](const void* data) {
        std::lock_guard<std::mutex> lock(mu);
        const auto& m=*static_cast<const SportModeState_*>(data);
        mode=m.mode();
        gait=m.gait_type();
        error_samples+=m.error_code()!=0;
        sport.add();
    });
    b2::MotionSwitcherClient status;
    status.SetTimeout(3.f);
    status.Init();
    std::this_thread::sleep_for(std::chrono::seconds(2));
    std::string form, name;
    const auto result=status.CheckMode(form,name);
    int service_rc=0;
    if (inventory) {
        go2::RobotStateClient robot;
        robot.SetTimeout(2.f);
        robot.Init();
        std::vector<go2::ServiceState> services;
        service_rc=robot.ServiceList(services);
        std::cout<<"ServiceList rc="<<service_rc<<" count="<<services.size()<<'\n';
        if(!service_rc) for(const auto& entry:services) {
            if(entry.name.empty() || entry.name.size()>80 ||
               !std::all_of(entry.name.begin(),entry.name.end(),[](unsigned char x) {
                   return std::isalnum(x) || x=='_' || x=='-' || x=='.';
               })) continue;
            std::cout<<"service "<<entry.name<<" status_raw="<<entry.status
                     <<" protect_raw="<<entry.protect<<'\n';
        }
    }
    std::this_thread::sleep_for(std::chrono::seconds(4));
    c.CloseChannel(); s.CloseChannel(); r.CloseChannel(); w.CloseChannel(); p.CloseChannel();
    std::lock_guard<std::mutex> lock(mu);
    std::cout << "CheckMode rc=" << result;
    if (!result) std::cout << " form=[" << form << "] name=[" << name << "]";
    std::cout << '\n';
    cmd.show("lowcmd"); state.show("lowstate"); sport.show("lf/sportmodestate"); remote.show("wirelesscontroller");
    raw.show("wirelesscontroller_unprocessed");
    if (state.n) std::cout << "soc=" << battery << " remote_field_nonzero=" << nonzero << " remote_field_changes=" << changes << '\n';
    if (sport.n) std::cout << "last_mode=" << mode << " gait=" << gait << " errors=" << error_samples << '\n';
    if (remote.n) std::cout << "nonzero_key_samples=" << pressed << " peak_axis=" << peak
                            << " invalid_samples=" << invalid << '\n';
    if (raw.n) std::cout << "raw_nonzero_key_samples=" << raw_pressed << " raw_peak_axis=" << raw_peak
                         << " raw_invalid_samples=" << raw_invalid << '\n';
    std::cout << "handset_link=unknown exclusive_access=unverified physical_stop=unverified\n";
    return result || service_rc || name.empty() || !state.n || !remote.n || invalid || raw_invalid ? 3 : 0;
}
