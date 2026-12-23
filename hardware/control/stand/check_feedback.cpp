// In-memory feedback timing tests. No robot client, threads or transport.
#define GO2W_INSERT
#include "fixture.hpp"
#include <cassert>
#include <iostream>
using namespace rig;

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

int main(){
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
