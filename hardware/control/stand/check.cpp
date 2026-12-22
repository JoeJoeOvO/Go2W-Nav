#include "fixture.hpp"
#include <cassert>
#include <iostream>
using namespace rig;
int main(){
    for(int test=0;test<=18;++test){
        auto a=fixture();
        int64_t t=1000*ms;
        Guard g;
        assert(g.sample(a,t)&&g.release(t)&&g.arm(t));
        for(int i=0;i<300;++i){
            t+=2*ms; ++a.tick();
            a.wireless_remote()[2]=i>=250?f1:0;
            assert(g.sample(a,t) && !g.next(t,true));
        }
        a.wireless_remote()[2]=0;
        for(int k=0;k<=15500;k+=2){
            t+=2*ms;++a.tick();
            follow(a,g);
            if(k==5000){
                switch(test){
                case 1:a.wireless_remote()[2]=32;a.wireless_remote()[3]=2;break;
                case 2:a.wireless_remote()[0]=0;break;
                case 3:a.wireless_remote()[2]=64;break;
                case 4:a.motor_state()[0].q()=NAN;break;
                case 5:a.motor_state()[15].dq()=9;break;
                case 6:a.motor_state()[3].q()=.45f;break;
                case 7:a.bms_state().soc()=10;break;
                case 8:a.imu_state().gyroscope()[0]=2;break;
                case 9:a.motor_state()[0].temperature()=61;break;
                case 10:a.tick()=0;break;
                case 11:t+=20*ms;break;
                case 12:g.echo(g.packet.value,t);break;
                case 13:a.motor_state()[8].mode()=0;break;
                case 14:a.imu_state().quaternion()[0]=.8f;break;
                case 15:assert(!g.next(t,false));break;
                case 16:
                    // Duplicate ticks cannot keep the feedback watchdog alive.
                    --a.tick();
                    for(int dt=0;dt<18;dt+=2){
                        auto now=t+dt*ms;
                        assert(g.sample(a,now)&&g.next(now,true));
                        g.echo(g.packet.value,now);
                    }
                    t+=18*ms;
                    assert(!g.next(t,true) && std::string(g.reason)=="feedback_timeout");
                    break;
                }
            }
            if(test==18 && k>=14500)a.motor_state()[2].q()=-2.f;
            if(!g.sample(a,t)||!g.next(t,true))break;
            auto& c=g.packet.value;
            assert(c.crc()==go2w::checksum(g.packet.bytes));
            for(int j=0;j<16;++j){
                auto& v=c.motor_cmd()[j];
                assert(v.mode()==1 && v.tau()==0 && v.dq()==0);
                if(j>=12)assert(v.q()==0 && v.kp()==0 && v.kd()==3);
            }
            if(test!=17 || k<5000)g.echo(c,t);
        }
        assert(g.phase==Guard::latched && !g.next(t+ms,true) && !g.sample(a,t+ms));
        if(!test)assert(g.writes==7750 && g.cycle.phase==Cycle::done && g.matched==g.writes);
        else assert(g.writes<=unsigned(test==16?2509:test==17?2512:test==18?7250:2500) && g.cycle.phase!=Cycle::done);
    }
    std::cout<<"cycle=7750 crc=OK wheel_zero=OK faults=18 latched=OK\n";
}
