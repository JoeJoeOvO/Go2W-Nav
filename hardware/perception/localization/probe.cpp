// Private-domain FAST-LIO. Timed diagnostics or controller-linked OCC, no command topics.
#include <arpa/inet.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#include <zlib.h>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <rclcpp/rclcpp.hpp>
#include <livox_ros_driver2/msg/custom_msg.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <nav_msgs/msg/odometry.hpp>

using Cloud = livox_ros_driver2::msg::CustomMsg;
using Imu = sensor_msgs::msg::Imu;
using Odom = nav_msgs::msg::Odometry;
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;
using Bytes = std::array<uint8_t, 2048>;
template<typename T> T get(const uint8_t* p) {
    T value;
    std::memcpy(&value,p,sizeof value);
    return value;
}
void check(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}
int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
}

struct Record {
    std::ifstream file;
    Bytes data{};
    uint64_t t = 0;
    bool imu;
    Record(const std::string& name, bool is_imu) : file(name,std::ios::binary), imu(is_imu) {
        check(bool(file),"archive open");
        if (!imu) {
            char header[11];
            check(file.read(header,11) && std::string(header,11)=="MID360RAW1\n","archive header");
        }
        next();
    }
    void next() {
        if (file.peek()==EOF) {t=UINT64_MAX; return;}
        file.ignore(8);
        if (!imu) {
            uint16_t length{};
            check(file.read(reinterpret_cast<char*>(&length),2) && length==1380,"record length");
        }
        check(bool(file.read(reinterpret_cast<char*>(data.data()),imu?60:1380)),"short record");
        t=get<uint64_t>(&data[28]);
    }
};

#ifdef GO2W_OCC
#include "recorder.hpp"
#endif

struct Feed {
#ifdef GO2W_OCC
    Recorder recorder;
#endif
    rclcpp::Node::SharedPtr node;
    rclcpp::Publisher<Cloud>::SharedPtr pc;
    rclcpp::Publisher<Imu>::SharedPtr inertial;
    rclcpp::Subscription<Odom>::SharedPtr odom;
    rclcpp::executors::SingleThreadedExecutor executor;
    uint64_t last[2]{}, packets[2]{}, gaps[2]{}, frames=0, zeros=0, poses=0;
    int64_t last_spin=0;
    Cloud scan;
    bool preview;
    Feed(const std::string& ns,bool allow_zero):preview(allow_zero) {
        node=rclcpp::Node::make_shared("check",ns);
        pc=node->create_publisher<Cloud>("points",10);
        inertial=node->create_publisher<Imu>("imu",100);
        odom=node->create_subscription<Odom>("odom",50,[this](Odom::SharedPtr msg) {
            auto &p=msg->pose.pose.position;
            auto &q=msg->pose.pose.orientation;
            std::cout<<"POSE "<<rclcpp::Time(msg->header.stamp).nanoseconds()<<" "<<now_ns()
                     <<" "<<std::setprecision(12)<<p.x<<" "<<p.y<<" "<<p.z<<" "
                     <<q.w<<" "<<q.x<<" "<<q.y<<" "<<q.z<<'\n';
#ifdef GO2W_OCC
            recorder.pose(*msg);
#endif
            ++poses;
        });
        executor.add_node(node);
        scan.header.frame_id="livox_frame";
        scan.points.reserve(20100);
        for(int i=0;i<100;++i) {
            if (pc->get_subscription_count()==1 && inertial->get_subscription_count()==1
                    && odom->get_publisher_count()==1) return;
            std::this_thread::sleep_for(75ms);
        }
        throw std::runtime_error("private ROS endpoints not paired");
    }
    void spin() {
        if (now_ns()-last_spin>2000000) {executor.spin_some(); last_spin=now_ns();}
    }
    void accept(int k,const Bytes& buf,int size) {
        auto b=buf.data();
        check(size==(k?60:1380) && b[0]==0 && get<uint16_t>(b+1)==size &&
              b[10]==(k?0:1) && b[11]==0 && get<uint16_t>(b+5)==(k?1:96),"unsupported packet");
        auto crc=get<uint32_t>(b+24);
        if (crc==0 && !k && preview) ++zeros;
        else check(crc!=0 && crc==crc32(0,b+28,size-28),"CRC failure");
        uint64_t stamp=get<uint64_t>(b+28);
        check(stamp>last[k] && stamp<INT64_MAX,"non-increasing or invalid timestamp");
        if(last[k] && stamp-last[k]>(k?8000000u:720000u)) ++gaps[k];
#ifdef GO2W_OCC
        if(recorder.link>=0){
            check(!gaps[k],"live packet gap");
            if(last[k])check(stamp-last[k]>=(k?2000000u:240000u),"live packet interval");
            if(!k && !crc)check(std::getenv("OCC_ZERO_ONCE") &&
                      std::string(std::getenv("OCC_ZERO_ONCE"))=="1","zero CRC not opted in");
            recorder.packets=packets[0]+(!k);
            recorder.imus=packets[1]+k;
            recorder.unchecked=zeros;
        }
#endif
        check(!last[k] || stamp-last[k]<100000000u,"stream interrupted");
        last[k]=stamp;
        ++packets[k];
        if (k) {
            Imu im;
            im.header.frame_id="livox_imu";
            im.header.stamp=rclcpp::Time(static_cast<int64_t>(stamp));
            im.orientation_covariance[0]=-1;
            for(int i=0;i<6;++i) check(std::isfinite(get<float>(b+36+4*i)),"invalid IMU");
            im.angular_velocity.x=get<float>(b+36);
            im.angular_velocity.y=get<float>(b+40);
            im.angular_velocity.z=get<float>(b+44);
            // This FAST-LIO build normalizes by mean initial acceleration magnitude.
            im.linear_acceleration.x=9.80665*get<float>(b+48);
            im.linear_acceleration.y=9.80665*get<float>(b+52);
            im.linear_acceleration.z=9.80665*get<float>(b+56);
#ifdef GO2W_OCC
            recorder.inertial(im);
#endif
            inertial->publish(im);
            return;
        }
        uint64_t span=uint64_t(get<uint16_t>(b+3))*100;
        check(span>0 && span<480000,"invalid sampling span");
        for(int i=0;i<96;++i) {
            uint64_t time=stamp+(span*i+47)/95;
            if(!scan.timebase) scan.timebase=time;
            if(time>=scan.timebase+100000000) {
                scan.header.stamp=rclcpp::Time(static_cast<int64_t>(scan.timebase));
                scan.point_num=scan.points.size();
#ifdef GO2W_OCC
                if(recorder.link>=0)check(scan.point_num>=19500 && scan.point_num<=20500,
                                          "incomplete live scan");
                recorder.scan(scan);
#endif
                pc->publish(scan);
                ++frames;
                scan.points.clear();
                scan.timebase=time;
            }
            const auto p=b+36+14*i;
            auto &pt=scan.points.emplace_back();
            pt.offset_time=time-scan.timebase;
            pt.x=get<int32_t>(p)*.001f;
            pt.y=get<int32_t>(p+4)*.001f;
            pt.z=get<int32_t>(p+8)*.001f;
            pt.reflectivity=p[12];
            pt.tag=p[13];
            pt.line=i%4; // synthetic line grouping, matches the archived preprocessing
#ifdef GO2W_OCC
            if(recorder.link>=0)check(std::abs(pt.x)<=300 && std::abs(pt.y)<=300 &&
                                      std::abs(pt.z)<=300,"invalid point coordinate");
            recorder.point(pt);
#endif
        }
    }
};

void replay(Feed& f,const std::string& dir) {
    Record cloud(dir+"/points.raw",false), imu(dir+"/imu.bin",true);
    const uint64_t first=std::min(cloud.t,imu.t);
    auto start=Clock::now();
    while(rclcpp::ok()) {
        Record &r=cloud.t<=imu.t?cloud:imu;
        if (r.t==UINT64_MAX) break;
        check(r.t>=first && r.t-first<55000000000ULL,"archive range");
        std::this_thread::sleep_until(start+std::chrono::nanoseconds(r.t-first));
        f.accept(r.imu,r.data,r.imu?60:1380);
        f.spin();
        r.next();
    }
}

void receive(Feed& f,const char* host,const char* lidar) {
    sockaddr_in addr{};
    addr.sin_family=AF_INET;
    in_addr source{};
    check(inet_pton(AF_INET,host,&addr.sin_addr)==1 && inet_pton(AF_INET,lidar,&source)==1,"IP");
    pollfd streams[3]{};
    int nstreams=2;
    for(int k=0;k<2;++k) {
        int fd=socket(AF_INET,SOCK_DGRAM|SOCK_CLOEXEC,0);
        streams[k]={fd,POLLIN,0};
        addr.sin_port=htons(k?56401:56301);
        check(fd>=0 && bind(fd,reinterpret_cast<sockaddr*>(&addr),sizeof addr)==0,"UDP port busy");
    }
#ifdef GO2W_OCC
    auto end=f.recorder.linked?Clock::time_point::max():Clock::now()+f.recorder.duration;
    // A closed consumer must end a linked capture even if both UDP streams stall.
    if(f.recorder.linked)streams[nstreams++]={f.recorder.link,0,0};
#else
    auto end=Clock::now()+12s;
#endif
    while(rclcpp::ok() && Clock::now()<end) {
        int n=poll(streams,nstreams,5);
        if(n>0 && nstreams==3 && streams[2].revents)throw std::runtime_error("OCC listener closed");
        if(n<0) break;
        for(int k=0;k<2;++k) if(streams[k].revents&POLLIN) {
            Bytes buf;
            sockaddr_in from{};
            socklen_t len=sizeof from;
            int size=recvfrom(streams[k].fd,buf.data(),buf.size(),MSG_DONTWAIT,
                              reinterpret_cast<sockaddr*>(&from),&len);
#ifdef GO2W_OCC
            if(f.recorder.link>=0)check(size>0 && from.sin_addr.s_addr==source.s_addr &&
                    ntohs(from.sin_port)==(k?56400:56300),"unexpected live source");
#endif
            if(size>0 && from.sin_addr.s_addr==source.s_addr) f.accept(k,buf,size);
        }
        f.spin();
    }
    for(int k=0;k<2;++k)close(streams[k].fd);
}
int main(int argc,char** argv) {
    try {
        check(argc==4 || argc==5,"args");
        const std::string mode=argv[1], ns=argv[2];
        check(ns.rfind("/go2w_probe_",0)==0,"private namespace");
        bool synthetic=mode=="synthetic" && argc==4;
        bool diagnostic=mode=="static_diagnostic" && argc==5;
        check(synthetic||diagnostic,"mode");
        rclcpp::init(0,nullptr);
        Feed f(ns,diagnostic);
#ifdef GO2W_OCC
        f.recorder.open(synthetic);
#endif
        if(synthetic) replay(f,argv[3]); else receive(f,argv[3],argv[4]);
        for(int i=0;i<100;++i) {f.spin();std::this_thread::sleep_for(10ms);}
#ifdef GO2W_OCC
        f.recorder.finish();
#endif
        std::cout<<"RESULT "<<mode<<" frames "<<f.frames<<" poses "<<f.poses
                 <<" packets "<<f.packets[0]<<" "<<f.packets[1]<<" gaps "<<f.gaps[0]<<" "<<f.gaps[1]
                 <<" zero_crc_cloud "<<f.zeros<<std::endl;
        rclcpp::shutdown();
        return (f.poses>5 && f.packets[1])?0:4;
    } catch(const std::exception& e) {std::cerr<<"STOP "<<e.what()<<std::endl; return 2;}
}
