// Included by the dedicated shared-library build only. Python never receives
// a motor writer. Only answer the outstanding single-use observation token.
static unsigned delivered=0;
static std::atomic<bool> used{false};

struct SignalRestore {
    void (*old_int)(int);
    void (*old_term)(int);
    void (*old_hup)(int);
    void (*old_pipe)(int);
    SignalRestore()
        : old_int(std::signal(SIGINT,stop_request)),
          old_term(std::signal(SIGTERM,stop_request)),
          old_hup(std::signal(SIGHUP,stop_request)),
          old_pipe(std::signal(SIGPIPE,SIG_IGN)) {}
    ~SignalRestore(){
        std::signal(SIGINT,old_int);
        std::signal(SIGTERM,old_term);
        std::signal(SIGHUP,old_hup);
        std::signal(SIGPIPE,old_pipe);
    }
};

extern "C" int slot_configure(int parkour_mode){
    std::lock_guard<std::recursive_mutex> lock(mon.mutex);
    if(mon.g.phase!=Gate::prior || mon.g.writes!=0 || (parkour_mode!=0 && parkour_mode!=1))return -1;
    return mon.g.planner.configure(parkour_mode==1)?0:-1;
}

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
    meta[0]=g.phase;meta[1]=p.stage;meta[2]=p.steps;meta[3]=p.deadline;meta[4]=p.issued_grid;
    if(!p.pending || p.token==delivered)return 0;
    if(t>=p.deadline || !feedback_current(t,p.source) || !feedback_current(t,g.last) ||
       (p.steps%5==0 && (p.issued_grid<=0 || p.issued_grid<p.previous_stamp || grid<p.issued_grid ||
                         p.issued_arrival<=0 || t-p.issued_arrival>=170*ms))){
        g.trip("inference_input_expired",t);return -1;
    }
    *out=p.issued_sample;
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
    abort_request=0;
    SignalRestore restore_signals;
    std::cout<<std::unitbuf;
    ChannelFactory::Instance()->Init(0,"eth0");
    System sys;
    for(int i=0;i<18 && !mon.stopped();++i)
        std::this_thread::sleep_for(50ms);
    if(mon.stopped())return 10;
    {std::lock_guard<std::recursive_mutex> lock(mon.mutex);mon.tracking=true;}
    for(int i=0;i<24 && !mon.stopped();++i)
        std::this_thread::sleep_for(50ms);
    int rc=mon.stopped()?10:sys.run();
    sys.output.reset();
    std::lock_guard<std::recursive_mutex> lock(mon.mutex);
    mon.tracking=false;
    std::cout<<"exit="<<rc<<" gate="<<mon.g.reason<<" skill_steps="<<mon.g.planner.steps<<"\n";
    return rc;
}catch(...){mon.trip("sdk_exception");return 40;}
