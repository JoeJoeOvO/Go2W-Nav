"""Audit historical walk01 timing using only two CSVs. Never load or run historical code."""
import csv
import math
from pathlib import Path
import time

def rows(p):
    if p.is_symlink() or not p.is_file() or p.stat().st_size>2_000_000:
        raise ValueError('CSV 不可读或超出预期大小')
    with p.open() as stream:
        return list(csv.DictReader(stream))

def summary(label,x):
    x=sorted(x)
    if not x:
        return
    print(label,'最小/中位/P95/最大', ' '.join('%.4f'%x[round((len(x)-1)*p)] for p in (0,.5,.95,1)))

def audit(raw, out):
    print('walk01 输入/输出',len(raw),len(out))
    starts=[int(r['start_ns']) for r in raw]
    ends=[int(r['last_ns']) for r in raw]
    stamps=[int(r['stamp_ns']) for r in out]
    for label,ts in [('输入',starts),('输出',stamps)]:
        gaps=[(b-a)/1e6 for a,b in zip(ts,ts[1:])]
        print(label,'时间不递增',sum(g<=0 for g in gaps),'间隔超过150ms',sum(g>150 for g in gaps))
        summary(label+'间隔 ms',gaps)
    for data,keys in ((raw,['cloud_gaps','imu_gaps','imu_packets','points']),(out,['resets','omitted','hits'])):
        for key in keys:
            v=[int(row[key]) for row in data]
            print(key,'非零行/最小/最大/末值',sum(x!=0 for x in v),min(v),max(v),v[-1])
    for times,tag in [(starts,'起始'),(ends,'结束')]:
        pairs=[min(range(len(times)),key=lambda i:abs(times[i]-s)) for s in stamps]
        near={i for i,s in zip(pairs,stamps) if abs(times[i]-s)<=1000000}
        delta=[(s-times[i])/1e6 for i,s in zip(pairs,stamps)]
        summary('输出减最近输入'+tag+' ms',delta)
        print('±1ms 内匹配的不同输入数',len(near),'未匹配输入行号(从1开始，前10个)',sorted(set(range(1,len(raw)+1))-{i+1 for i in near})[:10])
    xyz=[tuple(float(r[k]) for k in ('x','y','z')) for r in out]
    if not all(math.isfinite(c) for v in xyz for c in v):
        print('存在非有限位置')
        return
    print('XYZ 各轴跨度(原值)',*[round(max(c)-min(c),5) for c in zip(*xyz)])
    print('起止直线距离(原值)',round(math.dist(xyz[0],xyz[-1]),5))
    summary('帧间距离(原值)',[math.dist(a,b) for a,b in zip(xyz,xyz[1:])])
    summary('四元数模长',[math.sqrt(sum(float(r[k])**2 for k in ('qw','qx','qy','qz'))) for r in out])
    summary('处理时长 ms',[(int(r['mono_done_ns'])-int(r['mono_in_ns']))/1e6 for r in out])

def probe():
    import rclpy
    from nav_msgs.msg import Odometry
    from rclpy.qos import qos_profile_sensor_data
    rclpy.init(args=[])
    node=rclpy.create_node('go2w_odom_readonly',enable_rosout=False,start_parameter_services=False)
    try:
        times=[]
        def take(msg):
            times.append(time.monotonic())
        node.create_subscription(Odometry,'/Odometry',take,qos_profile_sensor_data)
        end=time.monotonic()+5
        while time.monotonic()<end:
            rclpy.spin_once(node,timeout_sec=.1)
        print('/Odometry 发布者',node.count_publishers('/Odometry'),'收到',len(times),'条')
        for name,types in node.get_topic_names_and_types():
            if 'nav_msgs/msg/Odometry' in types or name in ('/livox/lidar','/livox/imu'):
                print(name,'发布者',node.count_publishers(name))
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__=='__main__':
    d=Path.home()/'go2w_mid360_ws/hand_20261214_1811/dynamic/walk01'
    try:
        audit(rows(d/'input.csv'),rows(d/'frames.csv'))
    except (KeyError,ValueError,OSError,IndexError) as e:
        print('历史表格检查未完成',str(e)[:100])
    probe()
