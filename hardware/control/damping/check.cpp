#include "gate.hpp"
#include <cassert>
#include <iostream>
using namespace passive;
struct Scenario {
    Gate g;
    Low m{};
    int64_t t=1000*ms;
    Scenario(){
        m.bms_state().soc()=55;
        m.imu_state().quaternion()[0]=1;
        for(int i=0;i<16;++i){
            m.motor_state()[i].mode()=1;
            if(i<12 && i%3==2)m.motor_state()[i].q()=-2.5;
        }
        auto& r=m.wireless_remote();r[0]=0x55;r[1]=0x51;
        assert(step() && g.release(t) && g.arm(t));
    }
    bool step(unsigned key=0,bool repeat=false){
        t+=2*ms;
        if(!repeat)++m.tick();
        m.wireless_remote()[2]=key&255;m.wireless_remote()[3]=key>>8;
        return g.sample(m,t);
    }
    void start(){
        for(int i=0;i<300;++i){assert(step());assert(!g.allow(t,true));}
        for(int i=0;i<50;++i){assert(step(f1));assert(!g.allow(t,true));}
        assert(step() && g.allow(t,true));
    }
    void closed(){
        assert(g.phase==Gate::latched);
        assert(!step() && !g.allow(t,true) && !g.arm(t));
    }
};
int main(){
    Packet p;
    assert(p.value.crc()==go2w::checksum(p.bytes));
    for(int i=0;i<20;++i){
        auto& j=p.value.motor_cmd()[i];
        assert(j.mode()==1 && j.tau()==0 && j.kp()==0);
        if(i<16)assert(j.q()==0 && j.dq()==0 && j.kd()==3);
        else assert(j.q()==2.146e9f && j.dq()==16000 && j.kd()==0);
    }
    for(int test=0;test<16;++test){
        Scenario s;
        if(test==0) s.step(f1);
        else if(test==1)s.step(stop);
        else if(test==2)s.step(4);
        else{
            s.start();
            switch(test){
            case 3:
                for(int i=0;i<500;++i){assert(s.step(i>=380?l2:0));assert(s.g.allow(s.t,true));}
                assert(!s.step(stop,true));assert(s.g.writes==501);break;
            case 4: s.g.allow(s.t+2*ms,false);break;
            case 5: s.g.poll(s.t+20*ms);break;
            case 6: s.g.allow(s.t+6*ms,true);break;
            case 7: s.m.motor_state()[12].dq()=.5;s.step();break;
            case 8: s.m.motor_state()[5].q()=-1.4;s.step();break;
            case 9: s.m.wireless_remote()[0]=0;s.step();break;
            case 10:
                s.m.bms_state().soc()=10;assert(s.step());
                s.m.bms_state().soc()=9;assert(!s.step() && std::string(s.g.reason)=="battery");break;
            case 11:s.m.motor_state()[4].q()=NAN;s.step();break;
            case 12:for(int i=0;i<10;++i)s.step(0,true);break;
            case 13:for(int i=0;i<10;++i)s.step();break;
            case 14:for(int i=0;i<1500;++i){s.step();s.g.allow(s.t,true);}assert(s.g.writes==1500);break;
            case 15:s.m.imu_state().gyroscope()[0]=.5;s.step();break;
            }
        }
        s.closed();
    }
    std::cout<<"memory_only cases=16 crc="<<p.value.crc()<<" bytes="<<sizeof(Cmd)<<"\n";
}
