#pragma once
#include "gate.hpp"
namespace rig {
inline Low fixture(){
    Low a{};
    a.bms_state().soc()=60;
    a.imu_state().quaternion()[0]=1;
    a.wireless_remote()[0]=0x55;a.wireless_remote()[1]=0x51;
    for(int i=0;i<16;++i){
        auto& j=a.motor_state()[i];
        j.mode()=1;
        if(i<12)j.q()=i%3==0?(i/3%2?.55f:-.55f):i%3==1?1.3f:-2.55f;
    }
    return a;
}
inline void follow(Low& a,const Guard& g){
    if(!g.writes)return;
    for(int i=0;i<12;++i){
        const auto& j=g.packet.value.motor_cmd()[i];
        if(j.kp()>0)a.motor_state()[i].q()=j.q();
    }
}
}
