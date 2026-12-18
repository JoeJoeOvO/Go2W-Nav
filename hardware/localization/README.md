# Orin 上的独立 FAST-LIO

[首次部署与同步步骤](../README.md#首次部署与同步)适用于本机相同的系统环境。独立版本安装在 `/home/unitree/Go2W-Parkour/standalone-v1`。旧工作区和历史采集可不在设备上。机载检查由 `tools/onboard.bash` 从清空的环境启动，项目内保存缓存、临时文件、配置和日志。没有启动常驻服务。

[2026-12-19 三次机载实验源码快照](snapshots/2026-12-19/README.md)包含断网静止、遥控往返和走廊回环三个版本。默认部署仍使用本目录的程序。

## 日常检查

| 电脑仓库根目录 | Orin 入口参数 | 内容 |
|---|---|---|
| `bash hardware/lio.sh` | `audit` | 检查 ROS 路径、消息编解码、实际加载的项目通信库、可执行文件动态依赖与源码哈希 |
| `bash hardware/lio_replay.sh` | `synthetic` | 生成约 6 秒带校验值的模拟点云和 IMU，在域 67 本机独立命名空间运行 FAST-LIO |
| `bash hardware/project_replay.sh` | `replay` | 只读最近的模拟位姿，按 20 ms 步长统计接收间隔和数据年龄 |

模拟测试会临时生成输入文件，正常结束时移除。输出保留在 `localization/logs/synthetic.*/`，包括 `mapping.log`、`poses.log` 和 `summary.txt`。脚本检查输入无间隔异常、点云无零 CRC、位姿时间递增且至少 50 条，才更新 `latest-synthetic`。初始化阶段可能跳过扫描。静止合成房间的位姿变化不能作为真实定位精度。

实机短时静止定位单独使用 `lio_static.sh`，每次须另行确认现场静止、端口空闲以及是否允许零 CRC 点云仅用于该次诊断。电脑入口要求显式的 `GO2W_STATIC_CRC_DIAGNOSTIC=once`，机载端也检查确认参数。不要把参数写入环境配置、定时任务或自动重试。该入口被动占用 UDP 56301、56401，未配置雷达，不录制实机原始包，不接入控制。旧授权不可复用。

## 组成与约束

- 参考机器使用 Ubuntu 20.04 aarch64、Jetson R35、Python 3.8、系统 ROS 2 Foxy 和项目内的 venv 与 NumPy 1.23.5。需要系统编译器、CMake、colcon、ROS 消息生成工具、Foxy 的 CycloneDDS 兼容头文件、PCL、Eigen、zlib 等。运行时仍需要系统共享库。构建不安装系统包。
- `lio_build.sh` 传入[固定源码和许可](../third_party/README.md)，对构建副本适配 Foxy，编译 FAST-LIO、两组消息和收包程序。Livox 只编译消息。Unitree 仅含状态相关类型。构建时的 `source.sha256` 记录适配后版本。
- `deploy_dds.sh` 构建项目私有 CycloneDDS 0.10.2 和 rmw_cyclonedds_cpp 0.7.11。保留 Foxy 旧接口头文件优先顺序。状态读取进程使用该组合，缺失时退出，不回退到共享工作空间。模拟定位使用本机域的系统 ROS 默认通信实现。
- `deploy_tools.sh` 只分发诊断脚本。定位进程的里程计、地图、路径和 TF 话题单独重映射。默认不保存 PCD，不使用实时稠密地图输出。定位结束只停止本次启动的进程。
- 输出参考点为雷达内部 IMU。配置中的平移描述雷达与内部 IMU 的关系。机身安装位姿、时间偏移和运动漂移仍需实测。输出尚未转换成出发点坐标下的机身位姿，也没有接入 Planner、技能推理或控制。

## 离线检查原厂遥控回环

电脑端的 `loop_report.py` 只读完整的 `loop_diagnostic` 位姿日志。它要求记录里有一条 `UP`（初始化静止时雷达 IMU 前 400 个加速度的均值）、连续的 `POSE` 和数量匹配的 `RESULT`。默认 12 秒诊断没有这些回环标记。脚本不会启动任何实机程序。

在电脑的 hardware 目录下，用装有 NumPy 的 Python 环境，把两个站稳区间按相对首帧接收时间传入，单位为秒。下例只适用于 2026-12-19 的实测，日志在本地保留，不进 Git。

```bash
python -B localization/loop_report.py 26 36 264 273 < data/loop-d4ZedI93/poses.log
python -B -m unittest test_loop_report
```

窗口左闭右开。先排除起身、趴下、调头和未站稳区段。各取三轴中位位置，四元数统一符号后取分量中位数并归一化。以初始化加速度估计竖直方向，以上一次出发站姿下雷达 X 轴的水平投影为前向。只比较雷达内部 IMU 参考点，未补偿机身到雷达的安装平移。起终点间距包含实际停放差、姿态变化和定位漂移。保留原始轨迹，不做闭环优化。
