# Go2W 机载部署

从仓库根目录使用 [deploy.sh](deploy.sh)。这里保留 Orin 环境安装、定位与 OCC、模型导出与推理、机身控制、原厂恢复和构建校验。机器人使用项目目录 `/home/unitree/Go2W-Parkour`。Git 同步源码后仍要单独在 Orin 构建。

**当前暂缓实走。** 站立等待时曾发生停发后机身下落。反馈断流保护为 20 ms，网格调度仍可能触发 `missed_scan`。构建不会自动接管或启动运动。详见[控制边界](control/stand/README.md)。

## 连接

1. 在电脑上从 [device.example](device.example) 创建 `hardware/device.local`，填写本机直连网卡、地址和已核实的 Orin 主机指纹。核对本机 SSH 已保存的主机密钥。
2. 运行 `bash hardware/deploy.sh --check` 核对本地路由、指纹和第三方源码。该命令不登录 Orin。`--help` 列出操作。
3. 在一个终端运行 `bash hardware/deploy.sh lio_session`，登录后保留该窗口。在另一终端执行构建，结束后回到连接窗口按 Ctrl+C。连接最长 30 分钟。

## 已有设备

| 要做的事 | 在仓库根目录执行 |
|---|---|
| 查原厂模式和控制权 | `bash hardware/deploy.sh safety_authority`，详情见[原厂接口](safety/README.md) |
| 更新模型 | 按[模型部署](inference/README.md)导出、构建、核对包名 |
| 构建原厂恢复程序 | `bash hardware/deploy.sh damping_build` |
| 单独构建起卧程序 | `bash hardware/deploy.sh stand_build` |
| 构建实时感知和策略依赖 | `bash hardware/deploy.sh control_build field-build` |
| 绑定上一步的版本并构建平地程序 | `bash hardware/deploy.sh insert_build` |

控制程序以版本目录安装。更新控制代码或模型绑定后，按表格最后两行顺序重建。新平地目录名包含控制库、Python 入口和感知推理包三份摘要，`components` 记录依赖目录。保留现有设备上的旧版本。

## 首次部署

已有设备跳过初始化。新机先准备以下环境，仓库中的脚本不会安装系统依赖。

- 电脑使用 Linux、Bash、OpenSSH、iproute2、GNU tar 和 Python 3。初始化时，电脑要能从 `files.pythonhosted.org` 下载固定版本的 NumPy 1.23.5 和按需使用的 pip 25.0.1。模型导出还需要[主仓与导出依赖](inference/README.md)。
- Orin 使用 ARM64 Ubuntu 20.04、Python 3.8（含 venv 和开发头文件）、ROS 2 Foxy（含 colcon、ament、rosidl、rclcpp、rclpy、TF2、常用消息包和 pcl_conversions）。准备支持 C++17 的 g++、CMake、Eigen3、PCL 和 zlib 开发文件。另备[原厂 SDK](safety/README.md)与[推理环境](inference/README.md)。
- `check_orin` 只列出部分系统信息。`project_check` 会报告单项“待核对”，需逐项查看输出。安装消息包后再检查一次，确认 NumPy 和消息编解码通过。

1. 完成连接配置。运行 `bash hardware/deploy.sh check_orin` 核对系统。运行 `bash hardware/deploy.sh setup_project`，虚拟环境缺 pip 时运行 `bash hardware/deploy.sh project_pip`，然后运行 `bash hardware/deploy.sh project_numpy`。这些安装命令分别登录，在机载端只写入本项目。
2. 建立临时 SSH。仅首次运行无参数的 `bash hardware/deploy.sh`，从[固定源码](third_party/README.md)构建 FAST-LIO、消息包和私有 DDS。若 `standalone-v1` 已存在，初始化会停止。用 `bash hardware/deploy.sh project_check` 核对环境。
3. 按[SDK 说明](safety/README.md)准备独立的原厂头文件及 ARM64 库。按上表完成模型、恢复和控制组件构建。构建中自动运行的消息与反馈检查属于部署流程。

## 运行接口

- [实时感知](control/stream.py)通过私有连接接收 [MID-360 和 FAST-LIO 网格](perception/occ_onboard/recorder.hpp)。[帧定义](perception/frames.py)同时约定机身反馈布局和时序。雷达拆装后应重新核对安装位姿与时间对齐。零 CRC 点云默认拒收，无法逐包核验，例外仅限单次授权。
- [平地入口](control/stand/flat.py)提供受监督的 `run_once` 接口，调用[策略](control/controller.py)、[停车](control/parking.py)、[关节映射](control/lowlevel/README.md)和[原生控制](control/stand/trial.cpp)。导入模块不会触发运动。
- [交还原厂](control/damping/README.md)独立执行，可能延迟起立。没有开机自启或自动恢复。现场确认、独立停机和全程防坠仍然必要。
