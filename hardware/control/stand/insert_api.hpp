// Included by the dedicated shared-library build only. Python never receives
// a motor writer. Only answer the outstanding single-use observation token.
static unsigned delivered=0;
static std::atomic<bool> used{false};

extern "C" int slot_poll(int64_t arrival,int64_t grid,Feedback* out,int64_t* meta){
    std::lock_guard<std::recursive_mutex> lock(mon.mutex);
    auto& g=mon.g;auto& p=g.planner;
    auto t=now();
    if(!out||!meta||g.phase==Guard::latched)return -1;
    if(arrival<=0 || arrival>grid || grid>t || t-arrival>=200*ms ||
       arrival<p.arrival || grid<p.grid || (grid==p.grid && arrival!=p.arrival) ||
       (p.pulse && t-p.pulse>=20*ms)){
        g.trip("sensor_or_worker_timeout",t);return -1;
    }
    p.pulse=t;p.arrival=arrival;p.grid=grid;
    meta[0]=g.phase;meta[1]=p.stage;meta[2]=p.steps;meta[3]=p.deadline;
    if(!p.pending || p.token==delivered)return 0;
    if(t>=p.deadline || !feedback_current(t,g.last) || (p.steps%5==0 && grid!=p.previous_stamp)){
        g.trip("inference_input_expired",t);return -1;
    }
    *out=p.sample;
    delivered=p.token;
    return int(delivered);
}
extern "C" int slot_reply(unsigned token,const float* values,int parked){
    std::lock_guard<std::recursive_mutex> lock(mon.mutex);
    auto& g=mon.g;
    if(g.phase!=Guard::running || !token || token!=delivered || (parked!=0 && parked!=1) ||
        !g.planner.accept(now(),token,values,parked==1)){
        g.trip("bad_or_late_reply",now());return -1;
    }
    return 0;
}
extern "C" void slot_veto(){mon.trip("input_veto");}
extern "C" int slot_run()try {
    if(used.exchange(true) || !isatty(STDIN_FILENO))return 2;
    std::cout<<std::unitbuf;
    std::signal(SIGINT,stop_request);std::signal(SIGTERM,stop_request);
    std::signal(SIGHUP,stop_request);std::signal(SIGPIPE,SIG_IGN);
    ChannelFactory::Instance()->Init(0,"eth0");
    System sys;
    std::this_thread::sleep_for(900ms);
    {std::lock_guard<std::recursive_mutex> lock(mon.mutex);mon.tracking=true;}
    std::this_thread::sleep_for(1200ms);
    int rc=sys.run();
    sys.output.reset();
    std::lock_guard<std::recursive_mutex> lock(mon.mutex);
    mon.tracking=false;
    std::cout<<"exit="<<rc<<" gate="<<mon.g.reason<<" skill_steps="<<mon.g.planner.steps<<"\n";
    return rc;
}catch(...){mon.trip("sdk_exception");return 40;}
