"""Short observation only. Keep raw hardware indices until the mapping is measured."""
import math
import os
import time


def vector(v):
    return [v.x, v.y, v.z]


def fmt(xs):
    return ' '.join('%.4f' % x for x in xs)


def norm(xs):
    return sum(x*x for x in xs)**.5


class Sample:
    def __init__(self):
        self.times = []
        self.message = None
        self.first_tick = None
        self.first_stamp = None
        self.last_stamp = None
        self.backwards = 0

    def take(self, msg):
        self.times.append(time.monotonic())
        if self.message is None:
            self.first_tick = getattr(msg, 'tick', None)
        if hasattr(msg, 'header'):
            s = msg.header.stamp
            stamp = s.sec*1000000000+s.nanosec
            if self.last_stamp is not None:
                self.backwards += int(stamp <= self.last_stamp)
            else:
                self.first_stamp = stamp
            self.last_stamp = stamp
        self.message = msg

    def summary(self):
        n = len(self.times)
        if n < 2:
            return '%d 条' % n
        span = self.times[-1]-self.times[0]
        gaps = sorted((y-x)*1000 for x,y in zip(self.times, self.times[1:]))
        return '%d 条，%.1f Hz，接收间隔 P95/最大 %.1f/%.1f ms' % (
            n, (n-1)/max(span,1e-9), gaps[math.ceil(.95*len(gaps))-1], gaps[-1])


def describe(topic, sample):
    m = sample.message
    if m is None:
        return
    if hasattr(m, 'header'):
        print('  坐标系 %s，消息时间跨度 %.3f 秒，时间未递增 %d 次' %
              (m.header.frame_id or '(空)', (sample.last_stamp-sample.first_stamp)*1e-9, sample.backwards))
    if topic.endswith('/lowstate'):
        motors = m.motor_state
        print('  motor_state 槽位 %d，tick %s -> %s' % (len(motors), sample.first_tick, m.tick))
        print('  q  ', fmt(x.q for x in motors))
        print('  dq ', fmt(x.dq for x in motors))
        print('  mode', ' '.join(str(x.mode) for x in motors))
        print('  低层 IMU 四元数',fmt(m.imu_state.quaternion),'模长 %.4f' % norm(m.imu_state.quaternion))
        print('  角速度',fmt(m.imu_state.gyroscope),'加速度',fmt(m.imu_state.accelerometer))
    elif topic.endswith('/sportmodestate'):
        print('  消息原始 velocity',fmt(m.velocity))
    elif topic.endswith('/chassis_imu'):
        q=m.orientation
        print('  姿态模长 %.4f，姿态协方差首项 %g' % (norm([q.w,q.x,q.y,q.z]),m.orientation_covariance[0]))
        print('  角速度',fmt(vector(m.angular_velocity)),'加速度',fmt(vector(m.linear_acceleration)))
    else:
        print('  子坐标系',m.child_frame_id or '(空)','原始线速度',fmt(vector(m.twist.twist.linear)))


def main():
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Imu
    from nav_msgs.msg import Odometry
    topics = {'/unitree/chassis_imu':Imu, '/utlidar/robot_odom':Odometry,
              '/uslam/frontend/odom':Odometry, '/uslam/localization/odom':Odometry,
              '/lio_sam_ros2/mapping/odometry':Odometry}
    try:
        from unitree_go.msg import LowState, SportModeState
        topics.update({'/lowstate':LowState,'/lf/lowstate':LowState,
                       '/sportmodestate':SportModeState,'/lf/sportmodestate':SportModeState})
    except ImportError as e:
        print('宇树消息库未加载',e)
    rclpy.init(args=[])
    node = rclpy.create_node('go2w_readonly_%d'%os.getpid(),enable_rosout=False,start_parameter_services=False)
    try:
        print('正在只读接收，约 7 秒。无需操作机器人。')
        samples = {}
        for t,cls in topics.items():
            s = Sample()
            try:
                node.create_subscription(cls,t,s.take,qos_profile_sensor_data)
            except Exception as e:
                print(t,'无法订阅',str(e)[:180])
                continue
            samples[t]=s
        start = time.monotonic()
        while time.monotonic()-start < 7:
            rclpy.spin_once(node,timeout_sec=.05)
        for t,s in samples.items():
            print(t, '发布者', node.count_publishers(t), s.summary())
            if t!='/lf/lowstate' or samples.get('/lowstate',Sample()).message is None:
                describe(t,s)
        print('只读检查结束。频率为本进程实际接收值，关节为设备原始顺序。')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__=='__main__':
    main()
