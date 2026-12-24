// Included only in the dedicated sensor-only build of the private LIO probe.
#pragma once
#include <deque>
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>
#include <cstdlib>
#include <cstdio>
#include <Eigen/Geometry>

struct Recorder {
    using V = Eigen::Vector3d;
    using M = Eigen::Matrix3d;
    using Q = Eigen::Quaterniond;
    static constexpr double pi=3.141592653589793;
    static constexpr int bins=32*120, cells=48*32*18;
    struct Pose { int64_t t=0; V p; Q q; };
    struct Key { int64_t t; V root; std::vector<V> hits; };
    struct Ray { double range=std::numeric_limits<double>::infinity(); V xyz=V::Zero(); uint32_t offset=0; };
    struct Shot {
        uint64_t timebase;
        int64_t mono;
        std::vector<Ray> beams;
        uint64_t clouds,zeros,imu;
    };
    std::vector<Ray> collecting=std::vector<Ray>(bins);
    std::deque<Shot> queue;
    std::deque<Key> keys;
    std::ofstream output;
    int link=-1;
    bool linked=false;
    std::string output_path;
    static constexpr uint64_t segment_frames=3900;
    uint64_t packets=0, unchecked=0, imus=0;
    std::chrono::seconds duration{12};
    V acc=V::Zero();
    int imu_n=0, dropped=0;
    uint64_t frames=0;
    Pose prev;
    M level;
    const M mount=Eigen::AngleAxisd(pi/4,V::UnitY()).toRotationMatrix();
    const V lever{.29,0,.09}, internal{-.011,-.02329,.04412};
    std::array<bool,bins> mask{};
    std::array<bool,bins> sample{};

    static bool blocked(const V& dir) {
        const V low{-.26,-.17,-.14}, high{.24,.17,.07}, sensor{.29,0,.09};
        double a=0,b=1e12;
        for(int i=0;i<3;i++) {
            double v=dir[i];
            if(std::abs(v)<1e-8) v=v<0?-1e-8:1e-8;
            double x=(low[i]-sensor[i])/v, y=(high[i]-sensor[i])/v;
            a=std::max(a,std::min(x,y)); b=std::min(b,std::max(x,y));
        }
        return b>=a && b>0;
    }
    void open(bool synthetic) {
        if(const char* descriptor=std::getenv("OCC_LINK_FD")){
            check(!synthetic,"no synthetic live stream");
            link=std::stoi(descriptor);
            int type=0;
            socklen_t size=sizeof type;
            check(link>=3 && getsockopt(link,SOL_SOCKET,SO_TYPE,&type,&size)==0 &&
                  type==SOCK_SEQPACKET,"local packet socket required");
        }
        const char* out=std::getenv("OCC_FILE");
        check(out && *out && access(out,F_OK)!=0,"new OCC file required");
        if(!synthetic) {
            const char* seconds=std::getenv("OCC_SECONDS");
            std::string s=seconds?seconds:"";
            linked=s=="linked";
            if(linked){
                check(link>=0,"live socket required for linked stream");
                output_path=out;
            }else{
                check(s=="12" || s=="90" || s=="180" || s=="300" || s=="390","diagnostic duration");
                duration=std::chrono::seconds(std::stoi(s));
            }
        }
        output.open(out,std::ios::binary);
        output.write(synthetic?"G2WSIM01":"G2WOCC01",8);
        check(bool(output),"OCC file");
        for(int i=0;i<bins;i++) {
            double az=(i%120)*pi/60, el=(-7+(i/120)*59./31)*pi/180;
            mask[i]=blocked(mount*V(cos(el)*cos(az),cos(el)*sin(az),sin(el)));
        }
        for(int i=0;i<1024;i++) sample[i*(bins-1)/1023]=true;
    }
    void inertial(const Imu& im) {
        if(imu_n>=200) return;
        auto& a=im.linear_acceleration;
        acc+=V(a.x,a.y,a.z);
        if(++imu_n==200) {
            check(acc.norm()>1600 && acc.norm()<2300,"gravity initialization");
            V z=acc.normalized(), y=z.cross(mount.transpose()*V::UnitX());
            check(y.norm()>.2,"forward projection");
            y.normalize();
            level.row(0)=y.cross(z).transpose();
            level.row(1)=y.transpose();
            level.row(2)=z.transpose();
            std::cout<<"UP "<<z.transpose()<<std::endl;
        }
    }
    template<typename P>
    static auto point_tag(const P& pt,int)->decltype(uint8_t(pt.tag)){return uint8_t(pt.tag);}
    template<typename P>
    static uint8_t point_tag(const P&,long){return 0;}

    // Bin each point in packet order. No pose or future measurement needed.
    template<typename Point>
    void point(const Point& pt) {
        // Reject Livox Mid-360 low-confidence tags across all 3 protocol confidence groups (§2.4):
        // bits [1:0] spatial multipath/adhesion, bits [3:2] rain/fog/dust intensity, bits [5:4] background/glare.
        const uint8_t tag=point_tag(pt,0);
        if((tag&0x03u)>=0x02u || ((tag>>2)&0x03u)>=0x02u || ((tag>>4)&0x03u)>=0x02u) return;
        V v(pt.x,pt.y,pt.z);
        double d=v.norm();
        // Keep verified >=8 m returns so render() carves known-free space up to 8 m without placing a false wall,
        // matching src/go2w_nav/perception/occupancy.py; truly unswept/dropped bins remain +inf (unknown 00).
        if(!(std::isfinite(d) && d>=.1)) return;
        double el=asin(std::clamp(v.z()/d,-1.,1.))*180/pi;
        if(el< -7 || el>52) return;
        int col=(int(floor(atan2(v.y(),v.x())*60/pi+.5))+120)%120;
        int row=int(floor((el+7)*31/59+.5));
        Ray& b=collecting[row*120+col];
        if(d<b.range) b={d,v,pt.offset_time};
    }
    void scan(const Cloud& c) {
        // Snapshot at scan closure, not when a delayed pose arrives.
        queue.push_back({c.timebase,now_ns(),std::move(collecting),packets,unchecked,imus});
        collecting=std::vector<Ray>(bins);
        check(queue.size()<=32,"no timely odometry");
    }
    void pose(const Odom& odom) {
        auto& p=odom.pose.pose.position;
        auto& r=odom.pose.pose.orientation;
        Pose cur{rclcpp::Time(odom.header.stamp).nanoseconds(),V(p.x,p.y,p.z),Q(r.w,r.x,r.y,r.z)};
        check(cur.t>prev.t && cur.p.allFinite() && std::abs(cur.q.norm()-1)<.001,"pose");
        cur.q.normalize();
        // FAST-LIO stamps the end of the scan, potentially a few ms before the last raw point.
        while(!queue.empty() && int64_t(queue.front().timebase)+108000000<cur.t) {
            check(link<0 || !frames,"dropped matched scan");
            queue.pop_front(); dropped++;
        }
        check(!queue.empty(),"unpaired pose");
        const Shot& s=queue.front();
        check(std::abs(cur.t-int64_t(s.timebase)-100000000)<=8000000,"scan end mismatch");
        if(imu_n==200 && prev.t && cur.t-prev.t<150000000) {
            render(s,cur);
        } else {
            if(frames) throw std::runtime_error("pose gap");
        }
        prev=cur;
        queue.pop_front();
    }
    static int cell(const V& p) {
        int x=int(floor((p.x()+1.2)*10)),y=int(floor((p.y()+1.6)*10)),z=int(floor((p.z()+.8)*10));
        return (x>=0&&x<48&&y>=0&&y<32&&z>=0&&z<18)?x+48*(y+32*z):-1;
    }
    void render(const Shot& s,const Pose& cur) {
        int64_t begin=now_ns();
        const auto& beams=s.beams;
        M lidar=level*cur.q.toRotationMatrix(), body=lidar*mount.transpose();
        V root=level*cur.p+lidar*internal-body*lever;
        Q qb(body);
        double yaw=atan2(body(1,0),body(0,0));
        M local=Eigen::AngleAxisd(-yaw,V::UnitZ()).toRotationMatrix();
        std::array<uint8_t,cells> grid{};
        bool key=keys.empty() || cur.t-keys.back().t>=199999000 || (root-keys.back().root).norm()>=.2;
        if(key) keys.push_back({cur.t,root,{}});
        while(keys.size()>10 || cur.t-keys.front().t>2200000000) keys.pop_front();
        uint32_t count=0;
        for(int i=0;i<bins;i++) {
            auto& b=beams[i];
            if(mask[i] || !std::isfinite(b.range) || b.range<.1) continue;
            V unit_xyz=b.xyz/b.range;
            if(blocked(mount*unit_xyz)) continue;
            ++count;
            // Two-pose interpolation; no per-point IMU trajectory is assumed.
            double a=std::clamp(double(int64_t(s.timebase)+b.offset-prev.t)/(cur.t-prev.t),0.,1.);
            M rot=level*prev.q.slerp(a,cur.q).toRotationMatrix();
            V origin=level*((1-a)*prev.p+a*cur.p)+rot*internal;
            V o=local*(origin-root), dir=local*rot*unit_xyz;
            if(b.range<8.) {
                V world=origin+rot*b.xyz;
                if(key && sample[i]) keys.back().hits.push_back(world);
                int hit=cell(local*(world-root));
                if(hit>=0) grid[hit]=3;
            }
            double carve_limit=std::min(b.range,8.);
            for(int j=0;j<132 && .05*j<carve_limit;j++) {
                int k=cell(o+dir*(.05*j));
                if(k<0) break;
                if(!grid[k]) grid[k]=1;
            }
        }
        check(count>0,"empty scan");
        for(auto& k:keys) for(auto& pt:k.hits) {
            int idx=cell(local*(pt-root));
            if(idx>=0 && grid[idx]<2) grid[idx]=2;
        }
        const int64_t stamps[]={int64_t(s.timebase),cur.t,s.mono,begin,now_ns()};
        const double pose[]={root.x(),root.y(),root.z(),qb.w(),qb.x(),qb.y(),qb.z()};
        if(link>=0){
            // Cumulative counts cover initialization and all pose/keyframe inputs.
            const uint64_t header[]={0x314b4e494c574732ULL,uint64_t(frames)+1,s.clouds,s.zeros,s.imu};
            std::array<uint8_t,sizeof header+sizeof stamps+sizeof pose+sizeof count+cells> block;
            size_t cursor=0;
            auto put=[&](const void* v,size_t n){
                std::memcpy(block.data()+cursor,v,n);
                cursor+=n;
            };
            put(header,sizeof header); put(stamps,sizeof stamps); put(pose,sizeof pose);
            put(&count,sizeof count); put(grid.data(),grid.size());
            check(send(link,block.data(),cursor,MSG_DONTWAIT|MSG_NOSIGNAL)==ssize_t(cursor),
                  "OCC listener unavailable");
        }
        // Bound disk usage during attended waits. The live sequence never resets.
        if(linked && frames && frames%segment_frames==0){
            output.close();
            check(bool(output) && std::rename(output_path.c_str(),(output_path+".previous").c_str())==0,
                  "OCC rotation");
            output.open(output_path,std::ios::binary);
            output.write("G2WOCC01",8);
        }
        output.write(reinterpret_cast<const char*>(stamps),sizeof stamps);
        output.write(reinterpret_cast<const char*>(pose),sizeof pose);
        output.write(reinterpret_cast<const char*>(&count),sizeof count);
        output.write(reinterpret_cast<const char*>(grid.data()),grid.size());
        output.flush();
        check(bool(output),"OCC write");
        if(++frames==1 || frames%50==0) std::cout<<"OCC "<<frames<<" "<<cur.t<<" rays "<<count<<std::endl;
    }
    void finish() {
        output.close();
        check(bool(output) && frames>=30,"incomplete OCC");
        std::cout<<"OCC_DONE "<<frames<<" skipped_before_pose "<<dropped<<std::endl;
    }
};
