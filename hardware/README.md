# Go2W 实机部署与离线验证

本目录随主仓库管理，复用 [Planner](../docs/planner.md)、[感知代码](../src/go2w_nav/perception) 和 [冻结技能](../models/skills)。当前支持离线回放、只读检查和独立环境准备，没有运动指令发送入口。详见[输入与换模清单](interfaces.md)。

## 先在电脑上离线验证

在仓库根目录打开终端，使用已配置的项目 Python 环境。需要 PyTorch、NumPy、Pillow 和 Tk。下面的命令不需要连接机器人。

```bash
(
  cd hardware || exit 1
  export PYTHONPATH="$(cd ../src && pwd)"
  python -B -m unittest -v test_offline test_livox test_project_state && python -B offline.py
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
| `bash hardware/project_state.sh` | 用项目 Python 在独立进程订阅真实 /lowstate，首条到达后统计 12 秒，不占用 MID-360 端口 |
| `bash hardware/state.sh` | 只读订阅机身、关节和里程计话题 |
| `bash hardware/project_mid360.sh` | 在 Orin 项目内被动收包 6 秒，统计真实点云和 IMU 的接收连续性，不落盘 |
| `bash hardware/livox.sh` | 在电脑桌面预览 MID-360 点云，接收 20 秒 |
| `bash hardware/lio.sh` | 查看已有定位工程的配置与记录摘要 |
| `bash hardware/walk.sh` | 统计历史 walk01 数据，另查实时 /Odometry，机器人无需移动 |
| `bash hardware/setup_project.sh` | **会写入**，仅首次创建 Orin 项目，已有目录时退出 |
| `bash hardware/project_pip.sh` | **会写入**，仅在项目缺 pip 时按需运行，电脑联网下载、校验并传输安装包 |
| `bash hardware/project_numpy.sh` | **会写入**，为 Orin 项目 Python 3.8 安装校验过的 NumPy 1.23.5，已有 NumPy 时跳过，随后自动检查 |

`project_state.sh` 先核对域 67 的项目环境，随后在临时进程中读取现有 ROS 域及 cyclonedds_ws。按回调时间统计 20 和 100 ms 窗口，检查前 16 槽原始 q、dq 和 IMU 的有限性、四元数平方模约为 1。另统计设备 tick 重复及倒退，复核新消息覆盖时只接受数值合格且 tick 高于先前已接受最大值的消息。12 秒内不对回绕或重启自动重置。窗口末距回调的时间仅统计非空窗口。消息覆盖不代表控制延迟或关节映射已验证。

项目检查先核对独立环境。若找不到 `unitree_go`，只在单独的子进程尝试读取已有 `cyclonedds_ws` 中的消息包。该检查只用内存中的模拟消息，退出时不保留搜索路径。

`project_mid360.sh` 按 Orin 单调时钟切分 60 个 100 ms 接收窗口，按[雷达协议](https://github.com/Livox-SDK/livox_wiki_en/blob/master/source/tutorials/new_product/mid360/livox_eth_protocol_mid360.md) 分别比较两路包头的时间戳。窗口不代表完整扫描，间隔异常也不能直接判定丢包。零校验字段的包只计入预览统计，不用于估计或控制。

MID-360 预览和收包检查不能同时运行。两者均临时占用 Orin 上的 UDP 56301 和 56401，端口已占用时退出。零校验字段点云只用于看图。不要停止其他使用者的驱动或更改共享配置。

## 电脑、Git 远端和 Orin

本目录是主仓库的普通子目录。只有已提交并推送的版本才会出现在 Git 远端。Orin 上的独立目录由初始化脚本创建，未配置 Git 拉取或文件镜像。每次从电脑执行检查时，Orin 临时运行电脑当前版本的检查代码，可能包含尚未推送的本地改动。

- **电脑** 保存源码和测试。用主仓库的 Git 流程同步，保留 `hardware/device.example`。本机 `device.local`、虚拟环境、原始记录和日志不进 Git。采集文件放在 `hardware/data/`。手工复制整个文件夹会带上被忽略的文件。
- **Orin** 使用共享账号 `unitree` 下的独立运行目录 `/home/unitree/Go2W-Parkour`。检查脚本由电脑通过 SSH 临时传入，不需要在 Orin 克隆训练仓库。Git 同步不会更新已创建的机载环境。
- 在 Orin 登录窗口运行 `bash /home/unitree/Go2W-Parkour/scripts/enter.sh --check` 可检查项目环境。去掉参数进入项目子终端，输入 `exit` 退出。默认使用本机 ROS 域 67。状态和里程计探测在另外的进程中读取现有 ROS 环境。共享账号下的文件权限、硬件和算力仍由使用者共同管理。
