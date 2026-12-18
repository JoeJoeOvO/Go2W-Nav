# Go2W 实机部署与离线验证

本目录随主仓库管理，复用 [Planner](../docs/planner.md)、[感知代码](../src/go2w_nav/perception) 和 [冻结技能](../models/skills)。当前支持离线回放、只读检查和独立环境准备，没有运动指令发送入口。详见[输入与换模清单](interfaces.md)。

## 已部署的 Orin 怎么使用

在电脑仓库根目录执行 `bash hardware/lio.sh` 可检查机载依赖。已在 Orin 终端时直接运行下面这行，即使电脑断开也能在机载终端执行。它不接管机器人，也不读取雷达端口。

```bash
bash /home/unitree/Go2W-Parkour/standalone-v1/tools/onboard.bash audit
```

把末尾的 `audit` 换成 `check` 可测试模拟消息，换成 `synthetic` 可用模拟房间和 IMU 运行 FAST-LIO，换成 `replay` 可检查最近一次模拟输出。仅在允许读取机身状态时使用 `state`。所有命令都是单次运行，未配置开机自启、遥控器触发或运动控制。详见[定位与构建](localization/README.md)。

项目内维护 [FAST-LIO、消息定义和通信库源码](third_party/README.md)，运行与重建不读取其他人的工作空间或采集记录。仍依赖 Orin 的系统环境、传感器和原厂状态发布。共享账号 `unitree` 的其他使用者仍能修改项目文件，CPU、内存、网络与端口也共享。不要停用禾赛驱动、修改共享登录配置或改系统时钟。

## 先在电脑上离线验证

在仓库根目录打开终端，使用已配置的项目 Python 环境。需要 PyTorch、NumPy、Pillow 和 Tk。下面的命令不需要连接机器人。

```bash
(
  cd hardware || exit 1
  export PYTHONPATH="$(cd ../src && pwd)"
  python -B -m unittest -v test_offline test_livox test_project_state test_project_inputs test_project_replay test_lio test_standalone && python -B offline.py
)
```

默认用模拟观测和固定命令调用真实 Gait、Climb 权重。预期输出含 `synthetic`、`transport` 为 `none`、16 次决策和 80 个技能周期。测试里的随机 Planner 只用于检查换模接口。

## 在电脑上检查连接

每台电脑单独配置一次。已有 `hardware/device.local` 就跳过复制。新电脑先通过可信渠道核对 Orin 的 ED25519 指纹，确认直连 SSH 登录已保存对应主机密钥。

```bash
cp -n hardware/device.example hardware/device.local
```

按样例填写直连网卡名 `dev`、电脑地址 `src`、Orin 地址 `host`、MID-360 地址 `lidar`、已核实的主机指纹 `pin` 和桌面 Python 路径 `py`。样例地址仅作示意。该文件作为 Bash 配置加载，只使用自己核对过的内容，勿填写密码或私钥。

```bash
bash hardware/state.sh --check
```

所有下表入口都支持 `--check`。带该参数时仅核对电脑上的路由和已保存指纹，不连接 Orin。去掉该参数才会连接，密码只在本机终端的 SSH 提示中输入。

| 在电脑仓库根目录运行 | 用途 |
| --- | --- |
| `bash hardware/check_orin.sh` | 读取机型、系统和网络概况 |
| `bash hardware/project_check.sh` | 创建项目后，检查项目环境、模拟点坐标换算和 ROS 消息编解码，列出推理模块可见性 |
| `bash hardware/project_inputs.sh` | 同时检查 MID-360 点云、雷达 IMU 和 /lowstate 的接收覆盖，并对比静止时双 IMU 方向，约 6 秒 |
| `bash hardware/project_state.sh` | 用项目 Python 在独立进程订阅真实 /lowstate，首条到达后统计 12 秒，不占用 MID-360 端口 |
| `bash hardware/state.sh` | 只读订阅机身、关节和里程计话题 |
| `bash hardware/project_mid360.sh` | 在 Orin 项目内被动收包 6 秒，统计真实点云和 IMU 的接收连续性，不落盘 |
| `bash hardware/livox.sh` | 在电脑桌面预览 MID-360 点云，接收 20 秒 |
| `bash hardware/lio.sh` | 核对项目消息来源、实际加载的通信库、动态依赖与源码校验值 |
| `bash hardware/lio_replay.sh` | 在 Orin 上生成约 6 秒模拟输入、运行独立 FAST-LIO，保留项目内诊断日志 |
| `bash hardware/project_replay.sh` | 只读最近一次模拟定位输出，模拟 50 Hz 消费位姿，不启动节点 |
| `bash hardware/walk.sh` | 同 project_replay.sh，不查询实机定位 |
| `bash hardware/setup_project.sh` | **会写入**，仅首次创建 Orin 项目，已有目录时退出 |
| `bash hardware/project_pip.sh` | **会写入**，仅在项目缺 pip 时按需运行，电脑联网下载、校验并传输安装包 |
| `bash hardware/project_numpy.sh` | **会写入**，为 Orin 项目 Python 3.8 安装校验过的 NumPy 1.23.5，已有 NumPy 时跳过，随后自动检查 |

## 如何理解输出

`project_replay.sh` 使用机载单调时钟，从第一条位姿接收时间起，每 20 ms 读取当时已收到的最新一帧。10 Hz 位姿在 50 Hz 读取时自然会重复，距接收时刻超过 40 ms 的次数仅供离线分析。这里只测试相邻位姿差公式。实机还需要取得扫描时刻与决策时刻的机身位姿。

`project_state.sh` 在单独进程内通过项目自建通信库订阅原厂域 0 的 /lowstate。按回调时间统计 20 和 100 ms 窗口，检查前 16 槽原始 q、dq 和 IMU 的有限性、四元数平方模约为 1。另统计设备 tick 重复及倒退，复核新消息覆盖时只接受数值合格且 tick 高于先前已接受最大值的消息。12 秒内不对回绕或重启自动重置。窗口末距回调的时间仅统计非空窗口。消息覆盖不代表控制延迟或关节映射已验证。

`project_mid360.sh` 按 Orin 单调时钟切分 60 个 100 ms 接收窗口，按[雷达协议](https://github.com/Livox-SDK/livox_wiki_en/blob/master/source/tutorials/new_product/mid360/livox_eth_protocol_mid360.md) 分别比较两路包头的时间戳。窗口不代表完整扫描，间隔异常也不能直接判定丢包。零校验字段的包只计入预览统计，不用于估计或控制。

`project_inputs.sh` 先等待 /lowstate，再在独立线程接收雷达包。两路都使用 Orin 单调时钟，预热 200 ms 后统计 60 个 100 ms 窗口。窗口内至少出现一个非零点、一个通过校验的雷达 IMU 包，且五个 20 ms 子窗口各有一条数值检查合格且 tick 严格递增的 /lowstate，才计为覆盖。覆盖统计包含零校验字段点云，另报有校验通过点云的窗口数。该结果仅描述两路抵达程序的时间分布，无法据此判定设备时钟同步、传感器延迟、定位或控制性能。

静止时，联合检查使用 tick 递增的机身 IMU 和 CRC 通过的雷达 IMU，按相同的 100 ms 接收窗口分别求加速度均值。雷达 IMU 解码依据 [Livox 协议的 IMU 数据表](https://github.com/Livox-SDK/livox_wiki_en/blob/master/source/tutorials/new_product/mid360/livox_eth_protocol_mid360.md)。假定两只 IMU 轴分别与机身和雷达轴一致，检查仅绕 Y 轴旋转的角度及采用仿真 +45° 后的方向残差。只比较归一化方向，点云不参与计算。单一静止姿态无法确定完整旋转、平移或时间偏移，输出不得直接写作安装外参。

MID-360 预览、雷达单独收包检查和联合检查不能同时运行。三者均临时占用 Orin 上的 UDP 56301 和 56401，端口已占用时退出。零校验字段点云仅用于预览和接收统计。不要停止其他使用者的驱动或更改共享配置。

## 首次部署与同步

当前设备已部署。以下步骤供新设备使用，已有项目请勿重复初始化。系统要求见[构建说明](localization/README.md)。

1. 在电脑上按上文配置直连与主机指纹，执行 `bash hardware/deploy.sh --check` 复核本机路由、已保存指纹和源码校验值。此步骤不连接 Orin。
2. 只在空白设备运行 `bash hardware/setup_project.sh`。若提示缺 pip，执行 `bash hardware/project_pip.sh`。再执行 `bash hardware/project_numpy.sh`。首次安装由电脑联网获取校验过的 Python 包，Orin 无需联网。此时尚未编译的消息可能显示待核对。
3. 在一个电脑终端运行 `bash hardware/lio_session.sh`，输入密码后保持窗口打开。另一个终端运行 `bash hardware/deploy.sh`。首次部署会新建 `standalone-v1`，已有同名目录时停止。若中途失败，先检查对应日志，保留现场。
4. 以后只更新机载工具脚本时，在同样的临时连接下运行 `bash hardware/deploy_tools.sh`。新目录通过独立依赖检查、模拟定位和回放后，才切换 `tools` 链接。它不更新编译产物、系统环境或模型。更换 C++、配置、依赖需单独评估重建。
5. 完成后在连接窗口按 Ctrl+C。连接最多持续 30 分钟。日常检查入口使用独立 SSH 登录。

电脑主仓库保存源码、测试和依赖版本。Git 提交推送与 Orin 部署分开进行，均无自动同步。日常读取和定位使用 Orin 已部署的工具。环境初始化与 `project_check.sh` 通过 SSH 临时传入电脑脚本。保留 `device.example`，勿提交 `device.local`、凭据、采集、日志或虚拟环境。不要整体复制包含本机配置的文件夹。

Orin 的 `bash /home/unitree/Go2W-Parkour/scripts/enter.sh --check` 用于环境核对，去掉参数进入项目子终端，输入 `exit` 退出。默认 ROS 域 67、仅本机。实机状态订阅才在子进程使用域 0 和 eth0。点云预览直接被动接收 UDP，不受 ROS 域隔离保护。
