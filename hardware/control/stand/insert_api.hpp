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
// One supervised loop round. Reuse one DDS instance, including the interval
// between the on-site request and live map initialization. Never auto-rearm.
static std::shared_ptr<System> remote_sys;
static std::atomic<bool> remote_opened{false};
extern "C" void slot_remote_close(){
    {
        std::lock_guard<std::recursive_mutex> lock(mon.mutex);
        mon.remote=Monitor::closed;
    }
    std::atomic_store(&remote_sys,std::shared_ptr<System>{});
}

// Called under the monitor lock, outside the motor loop. Record transitions
// and the first veto, never a stream of raw handset samples.
static int gesture_log(RemoteRequest& r,RemoteIssue error={}){
    if(error)r.cancel(error);
    if(r.events!=r.reported){
        r.reported=r.events;
        std::cout<<"gesture="<<(&r==&mon.take?"site":"return")
                 <<" code="<<r.issue.code<<" reason="<<r.issue.reason
                 <<" tap_ms="<<r.tap_ms<<" gap_ms="<<r.gap_ms<<" hold_ms="<<r.hold_ms
                 <<" latched="<<r.blocked<<" mode="<<mon.mode<<" gait="<<mon.gait<<"\n";
    }
    return r.blocked?r.issue.code:0;
}
extern "C" int slot_wait_site_rise()try {
    const char* finish=std::getenv("GO2W_LOOP_FINISH");
    if(!finish || !*finish)return 2;
    if(!isatty(STDIN_FILENO) || used || remote_opened.exchange(true))return 2;
    SignalRestore signals;
    std::cout<<std::unitbuf;
    ChannelFactory::Instance()->Init(0,"eth0");
    auto sys=std::make_shared<System>();
    std::atomic_store(&remote_sys,sys);
    std::this_thread::sleep_for(1500ms);
    if(sys->mode()!=1)return 350;
    if(writers(sys->rd)!=1)return 351;
    {
        std::lock_guard<std::recursive_mutex> lock(mon.mutex);
        auto t=now();
        if(abort_request)return 340;
        if(mon.errs)return 341;
        if(mon.nsport<6 || t-mon.last_status>=150*ms)return 344;
        if(t-mon.last_cmd>=20*ms)return 345;
        mon.remote=Monitor::transit;
    }
    const auto until=now()+600000*ms;
    std::cout<<"WAIT_SITE_RISE_F1 factory=ai-w time_limit_s=600\n";
    while(now()<until && !abort_request){
        std::this_thread::sleep_for(10ms);
        // This flag is only consumed in factory standby, never during control.
        bool end_loop=::access(finish,F_OK)==0 || errno!=ENOENT;
        std::lock_guard<std::recursive_mutex> lock(mon.mutex);
        auto t=now();
        mon.take.check_time(t);
        if(int rc=gesture_log(mon.take))return rc;
        if(mon.errs)return gesture_log(mon.take,{341,"sport_error"});
        if(end_loop)return gesture_log(mon.take,{353,"finish_requested"});
        if(t>=until)return gesture_log(mon.take,{352,"site_timeout"});
        if(abort_request)return gesture_log(mon.take,{340,"host_stop"});
        if(!mon.take.confirmed(t))continue;
        if(auto error=mon.context_error(t,true))return gesture_log(mon.take,error);
        if(writers(sys->rd)!=1)return gesture_log(mon.take,{351,"factory_writer_count"});
        // Carry freshness across the callback handoff. Only the accepted
        // long press can authorize a rise, never a subsequent early tap.
        mon.remote=Monitor::onsite;
        mon.g.last=mon.take.last;
        mon.g.tick=mon.take.tick;
        mon.rise_key.discarded=mon.take.key==f1;
        mon.g.planner.extended_ready=true;
        mon.rise_key.approved_rise=mon.take.approved;
        mon.site_until=mon.take.approved+16000*ms;
        mon.tracking=true;
        std::cout<<"SITE_REQUESTED initializing_local_map=1 rise=1"
                 <<" ready_limit_ms="<<mon.g.planner.ready_limit()/ms<<"\n";
        return 0;
    }
    std::lock_guard<std::recursive_mutex> lock(mon.mutex);
    if(abort_request)return gesture_log(mon.take,{340,"host_stop"});
    return gesture_log(mon.take,{352,"site_timeout"});
}catch(...){return 40;}

extern "C" int slot_run()try {
    if(used.exchange(true) || !isatty(STDIN_FILENO))return 2;
    auto shared=std::atomic_load(&remote_sys);
    {
        std::lock_guard<std::recursive_mutex> lock(mon.mutex);
        if(!shared || mon.remote!=Monitor::onsite || mon.take.blocked || !mon.take.approved ||
           mon.rise_key.approved_rise!=mon.take.approved)return 2;
    }
    SignalRestore restore_signals;
    std::cout<<std::unitbuf;
    System& sys=*shared;
    for(int i=0;i<18 && !mon.stopped();++i)
        std::this_thread::sleep_for(50ms);
    if(mon.stopped()){
        std::lock_guard<std::recursive_mutex> lock(mon.mutex);
        std::cout<<"exit=10 gate="<<mon.g.reason<<" skill_steps=0\n";
        return 10;
    }
    {std::lock_guard<std::recursive_mutex> lock(mon.mutex);mon.tracking=true;}
    for(int i=0;i<24 && !mon.stopped();++i)
        std::this_thread::sleep_for(50ms);
    int rc=mon.stopped()?10:sys.run();
    sys.output.reset();
    std::lock_guard<std::recursive_mutex> lock(mon.mutex);
    mon.tracking=false;
    if(mon.remote==Monitor::onsite && normal_remote_finish(mon.g,rc) &&
       !abort_request && !mon.errs && writers(sys.rd)==0){
        mon.remote=Monitor::returning_control;
        mon.restore_until=handback_deadline(now());
    }
    std::cout<<"exit="<<rc<<" gate="<<mon.g.reason<<" skill_steps="<<mon.g.planner.steps
             <<" ignored_early_f1="<<mon.rise_key.ignored
             <<" ready_expired="<<mon.g.planner.ready_expired
             <<" ignored_late_f1="<<mon.rise_key.late<<"\n";
    return rc;
}catch(...){mon.trip("sdk_exception");return 40;}

// Called only after successful parking and shutdown of the sensor stream.
// No motor writer exists here. A fresh tap and hold are mandatory.
extern "C" int slot_wait_handback()try {
    auto sys=std::atomic_load(&remote_sys);
    if(!sys || !isatty(STDIN_FILENO))return 2;
    SignalRestore signals;
    auto& r=mon.handback;
    auto check_return=[&](int64_t t)->int{
        r.check_time(t);
        if(int rc=gesture_log(r))return rc;
        if(mon.remote!=Monitor::returning_control || !normal_remote_finish(mon.g,0) || sys->output)
            return gesture_log(r,{360,"return_not_eligible"});
        if(t>=mon.restore_until)return gesture_log(r,{361,"return_timeout"});
        if(auto error=mon.context_error(t,false))return gesture_log(r,error);
        return 0;
    };
    {
        std::lock_guard<std::recursive_mutex> lock(mon.mutex);
        if(int rc=check_return(now()))return rc;
    }
    if(sys->mode()!=0)return 362;
    if(writers(sys->rd)!=0)return 363;
    {
        std::lock_guard<std::recursive_mutex> lock(mon.mutex);
        const auto t=now();
        if(int rc=check_return(t))return rc;
        // A gesture during sensor teardown never carries into this window.
        r=RemoteRequest{};
        std::cout<<"WAIT_RETURN_F1 vacant=1 remaining_ms="<<(mon.restore_until-t)/ms<<"\n";
    }
    while(!abort_request){
        std::this_thread::sleep_for(10ms);
        {
            std::lock_guard<std::recursive_mutex> lock(mon.mutex);
            auto t=now();
            if(int rc=check_return(t))return rc;
            if(!r.confirmed(t))continue;
        }
        if(sys->mode()!=0)return 362;
        if(writers(sys->rd)!=0)return 363;
        {
            std::lock_guard<std::recursive_mutex> lock(mon.mutex);
            auto t=now();
            if(int rc=check_return(t))return rc;
            if(!r.confirmed(t))return gesture_log(r,{364,"return_feedback_stale"});
            mon.remote=Monitor::verifying_factory;
        }
        if(abort_request)return 340;
        if(writers(sys->rd)!=0)return 363;
        int rc=sys->service.SelectMode("ai-w");
        std::cout<<"remote_restore_rc="<<rc<<"\n";
        if(rc!=0)return 365;
        for(int i=0;i<160 && !abort_request;++i)std::this_thread::sleep_for(100ms);
        if(abort_request)return 340;
        if(sys->mode()!=1)return 366;
        if(writers(sys->rd)!=1)return 367;
        std::lock_guard<std::recursive_mutex> lock(mon.mutex);
        const auto t=now();
        std::cout<<"factory_mode="<<mon.mode<<" errors="<<mon.errs<<"\n";
        if(int rc=gesture_log(r))return rc;
        if(mon.errs)return 341;
        if(t-mon.last_status>=150*ms)return 344;
        if(t-mon.last_cmd>=20*ms)return 345;
        return 0;
    }
    return 340;
}catch(...){return 40;}
