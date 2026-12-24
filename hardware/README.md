# Go2W 机载部署与闭环 Sim2Sim 使用手册

从仓库根目录使用 [`deploy.sh`](deploy.sh)。本目录包含 Jetson Orin 环境初始化、Livox Mid-360 + FAST-LIO 实时局部占据栅格（OCC）、V3 双技能（默认）与 V4 四技能 ONNX 导出与 TensorRT 推理、500 Hz 原生 C++ 安全状态机与阻尼保护、原厂模式恢复，以及直接编译真机 C++ 状态机头文件的 **1:1 MuJoCo 200 Hz 闭环 Sim2Sim（[`sim2sim/`](sim2sim/)）**。

**日常只用 [3 米循环待命入口](#61-固定启动命令)**。运行 `bash hardware/deploy.sh loop --version` 可离线查看本地版本。实走需要另行确认。

> 最近一次两轮实走中，第一轮正常停车、手柄交还并返回待命，第二轮再次接管成功，随后因 `motion` 退出。触发项尚未查明。站立等待期间也曾出现停发后机身下落。详见[当前限制](control/stand/README.md)。

> **安全前提**：实机电机控制具有物理风险。所有带电机写入的入口均**无开机自启、无故障重跑、无自动接管**，必须在**专人现场监护、全程可靠防坠吊带保护、四轮着地且机身升降平移净空充足、专人手持原厂遥控器随时可按 `L2+B` 急停**的条件下通过交互终端明确授权本次会话。

---

## 已有设备更换 V3 Planner

在电脑端仓库根目录操作。只需把第一行的路径换成可信的单地形或 Mixed 检查点。使用相同的冻结 Gait、Climb 和[模型接口](inference/interfaces.md)，不必改代码、模型目录或手填推理包编号。

```bash
bash hardware/deploy.sh export models/planner/v3/mixed16384/checkpoint_002000.pt
bash hardware/deploy.sh simulate
bash hardware/deploy.sh update_model --dry-run
```

前三条都在电脑上运行。导出时可加 `--sha256 已知摘要`。默认仿真从趴姿开始，使用 3 米平地目标、1.5 m/s 前进命令上限、独立停车和收腿。也可用 `bash hardware/deploy.sh simulate --terrain bar --level 3` 另看地形表现。地形仿真不能代替平地验证。部署侧完成停车与训练侧的终点判定分别验收。

仅在需要实际更新、已有机载基础环境且循环待命已结束时，按第 3.1 节在终端 A 开启 `bash hardware/deploy.sh lio_session`，保留窗口。在终端 B 执行以下命令。

```bash
bash hardware/deploy.sh update_model
```

该命令构建或复用同一份 TensorRT 包，核对参考输出、安装配套控制程序、切换固定入口。不会启动待命、切换控制权或发电机指令。完成更新后，按第 5 节只读预检，再按第 6 节单独启动 `bash hardware/deploy.sh loop`。实机仍限 3 米平地，遥控手势和安全保护不变。新设备仍按第 3、4 节准备环境和恢复工具。

本地候选记录和校验说明见[换模型流程](inference/README.md)。通用入口适用于 V3 双技能。原发布包和显式 V4 仍可走下文的手动流程。

## 一、部署链路架构速览

1. **三频解耦与写权隔离**：
   - **10 Hz 隔离感知（C++ `occ_record`）**：在 `ROS_LOCALHOST_ONLY=1`、`ROS_DOMAIN_ID=67` 下配对 Mid-360 点云与 FAST-LIO 里程计，过滤 Livox 三组低置信度标签，`>= 8 m` 回波雕刻 `< 8 m` 自由空间（`1`），融合关键帧（`2`）与当前命中（`3`）输出 `18×32×48` 网格，经私有 `SOCK_SEQPACKET` 单向推送给 Python。
   - **10 Hz 规划 + 50 Hz 单技能硬路由（Python，无 DDS 写柄）**：每 100 ms 由 `Planner` 选定唯一技能并由 `scan_delta` 补偿异步扫描延迟；每 20 ms **仅推理当前激活的那 1 个冻结 Skill Actor**，经 1.0 s 启动渐变、周期相位过零二维限斜率（`<= 2.8 m/s²`）驻车与单步 PD/关节限位重检后回复一次性 `token`。
   - **500 Hz（2 ms）原生伺服（C++ `Guard/Planner/Cycle`）**：唯一持有 CycloneDDS `rt/lowcmd` 写柄，强制核验 20 ms 递增反馈 tick、唯一发布者、订阅数 `>= 2`、CRC32 与逐包回读 echo。
2. **两级故障保护（[`control/stand/gate.hpp`](control/stand/gate.hpp)）**：
   - **白名单运行态 veto**（扫描/推理超时、跟踪误差、行走时限等，且活动轨迹处于 `align / rise / hold / lower` 抬起阶段、无硬故障）：单次不可重入进入 **1.5 s（750 包）粘性阻尼缓降**（腿 `Kp=0, Kd=4`，轮 `Kp=0, Kd=1`），首包等待新递增 tick，到期停写并执行有界尾包 echo 校验。
   - **硬急停与硬件异常**（遥控器 `L2+B`、电机掉模式/超温 `>=60°C`/非有限 `q,dq,tau`、手柄失联、失权、echo 丢失）：置黏着位 `hard_fault` **0 阻尼包立即停写**。
3. **四摘要强绑定**：Orin 项目根目录固定为 `/home/unitree/Go2W-Parkour`。构建产物按内容 SHA-256 寻址，平地运行目录通过三行 `components` 清单强绑定 `control-<id>`、`insert-<id>` 与 `trt-<id>`，启动前双向核验。

---

## 二、上机前本地 MuJoCo 1:1 闭环 Sim2Sim 预检

**默认使用 V3 双技能（Gait、Climb）和 Mixed Planner。** Sim2Sim 在指定目录不存在时自动导出 V3。要新建 V4 四技能包，请指定 `--abi v4` 并使用独立目录。若已指定现有包，仿真沿用该包的版本。显式传入的 `--abi` 与包内版本不一致时会报错。V4 专用的 `pcdr_mixed` 示例见下文。

离线验证需要主仓 Python 环境（包括 PyTorch、PyYAML、trimesh，另装 SciPy）、ONNX、ONNX Runtime、MuJoCo（已验证 3.3.7）、支持 C++17 的 g++ 和 Eigen3 头文件。若 Eigen3 未安装在 `/usr/include/eigen3`，将包含 `Eigen/Geometry` 的头文件根目录加入 `CPLUS_INCLUDE_PATH`。在仓库根目录用 `python -B -m pytest -q tests/hardware` 验证双版本导出和闭环仿真。若未安装 MuJoCo，闭环测试会跳过。

### 复现训练地形

MuJoCo 直接使用 [训练地形生成器](../src/go2w_nav/tasks/terrains/) 和 [当前地形配置](../configs/planner/terrains/)，覆盖 16 类、L0–L5、每级 4 种布局。阶梯和斜坡可用训练名称，也保留 `stairs_up/down` 和 `slope_up/down` 四个简写。横杆、巨石、斜台及立柱使用原始凸网格，粗糙地面与坡面按原网格的对角线生成高度场。坐标原点位于单条赛道起始边的中心，X 向前、Y 向左。MuJoCo 只加载这一条赛道，不复制 Isaac Lab 的相邻环境、物理求解器或材质随机化。旧权重若保存了不同的历史地形参数，需要另行比对。

选定模型后，可在工作站运行以下命令。仅检查几何和判定逻辑时，使用最后一条，无需加载权重。

```bash
bash hardware/deploy.sh simulate --terrain boulder --level 4 --split validation --variant 2 --map-seed 123 --navigation-seed 42
bash hardware/deploy.sh simulate --terrain flat --training-lane --level 3
python -B -m pytest -q tests/hardware/test_sim2sim_terrain.py
```

- 两个仿真入口共用 `--split train|validation|test`、`--variant 0..3` 和 `--map-seed`。默认训练组、布局 0、地图种子取自训练配置（当前 123）。`--navigation-seed` 让训练采样器在 CPU 上独立生成起点、朝向和目标，省略时使用标准路线。相同种子无法保证复现 GPU 批量训练中的某个回合。独立脚本的 `--seed` 控制传感器扰动。
- `deploy.sh simulate` 无参数固定运行 3 米平地部署检查，保留室内远处回波。平地加 `--training-lane` 后才按训练难度取距离，标准 L3 为 7.5 米。训练地形仿真写入 `terrain.json`，不会替代 `simulation.json`。独立脚本直接按训练地图运行，`--flat-distance` 用于手动指定平地距离。
- `route` 记录布局、种子和实际起终点。训练地形每 20 ms 用 MuJoCo 的轮心和接触力调用 [训练判定](../src/go2w_nav/tasks/navigation/gates.py)。`training_outcome` 为 `success` 才代表满足当前训练的通关与停车规则。当前要求在终点半径内水平速度连续 15 步低于 0.2 m/s，并满足支撑条件。`incomplete` 表示仿真结束时仍未达到要求，手动覆盖路线时不计分。顶层 `success` 单独表示部署流程及停车检查结果。

**V4 高台回归**　MuJoCo 直接采用训练地形的 6 米宽跑道。在训练集布局 0、标准路线、`walk`、`parkour`、`--cap 2.4` 下，本次复测的 V4 `mixed` 在 L1（15 cm）通关并停车，在 L4（60 cm）摔倒，随后因当前扫描回波不足停止。L4 仍按失败记录，命令返回 1。回归测试检查场景、通关和失败报告是否一致。单次结果不能代表其他布局或 V3 的通过率。

### 批量验收当前选定的 V3 Planner

在工作站仓库根目录运行。先用 `export` 选定一个 V3 检查点，整个批次使用同一个 Planner。仅预览计划无需模型。批量验收只用本地 MuJoCo，不连接机器人，不更新机载模型，也不产生严格平地上机凭证。

```bash
# 仅预览，不创建输出
bash hardware/deploy.sh batch --dry-run

# 先跑指定的四类地形，每类两个难度，一种布局
bash hardware/deploy.sh batch --terrains flat bar high_platform stairs_up --levels 0 3 --variants 0

# 全量验证，原命令可续跑
bash hardware/deploy.sh batch
```

默认在 `validation` 上按 16 类 × 6 级 × 4 种布局运行 384 场，包含训练平地。每场从趴姿运行完整流程，使用 `parkour` 仿真保护、1.5 m/s 前向命令上限和当前训练配置中的时限。默认地图种子来自配置，导航种子固定为 42，方便不同模型复现同一批路线。可用 `--navigation-seeds 42 43 44` 为每个布局采三条路线，用 `--split test` 选择测试集。只想从站姿看行走时可指定 `--lifecycle walk`，此时不含完整起卧与原生控制周期。

输出位于 `outputs/hardware/planner/batch/<批次编号>/`，设置 `GO2W_SWAP_DIR` 时在该目录下的 `batch/`。先打开 `report.md` 查看各地形、各难度的通过率，再查 `summary.csv` 的分组统计和 `trials.csv` 的逐场记录。编号 JSON 保存完整单场结果，`manifest.json` 保存模型与代码摘要、依赖版本和场景配置。

- 训练通关、所选部署流程通过、停车达到 `observed_quiet`、训练与流程同时通过分列统计。难度表显示同时通过的比例。流程失败时可查看 `stop_reason` 和 `motion_detail`。未完成训练判定的有效回合计为未通过。
- 每场结束后写一次记录，每 16 场及正常结束或按 Ctrl+C 时更新汇总。再执行相同命令会保留已测的成功与失败，补跑待测和报错场次。报错和待测场次单列，不进入百分比分母。模型、代码、依赖版本或计划变更会另建批次。
- 正常完成后，全通过的退出码为 0，存在未通过场次为 1，存在单场运行错误为 2。遇到文件损坏、依赖缺失或模型和代码中途变更时会停止并提示原因。

### 部署流程回归

任何权重或控制代码变更后，上机前先在工作站跑通原生 500 Hz C++ 状态机闭环验收（`full` 模式直接用 `g++` 编译真机 `gate.hpp / planner.hpp / cycle.hpp`）：

```bash
# 1. 严格平地包络完整实机周期（折叠趴姿双帧测高 -> F1 起立 -> F1 行走 3.0 m -> 相位过零驻车 -> C++ 收腿卸力）
python scripts/hardware/run_sim2sim.py \
  --package outputs/orin-export-v3 --terrain flat --flat-distance 3.0 \
  --use-flat-precheck-goal --lifecycle full --envelope strict_flat --cap 1.5

# 2. 原生 C++ 故障分级验收（运行态 veto 完整 749–750 包阻尼 vs L2+B / 断 echo 0 包瞬停）
python scripts/hardware/run_sim2sim.py \
  --package outputs/orin-export-v3 --terrain flat --flat-distance 2.5 \
  --inject-fault-at-step 25 --inject-fault-type veto
python scripts/hardware/run_sim2sim.py \
  --package outputs/orin-export-v3 --terrain flat --flat-distance 2.5 \
  --inject-fault-at-step 25 --inject-fault-type estop
python scripts/hardware/run_sim2sim.py \
  --package outputs/orin-export-v3 --terrain flat --flat-distance 2.5 \
  --inject-fault-at-step 0 --inject-fault-type no_echo

# 3. 可选 V4 四技能包的复杂地形与异步扫描延迟校验（显式开启 parkour 宽包络 + PCDR 15–65 ms 扫描延迟）
python scripts/hardware/run_sim2sim.py \
  --package outputs/orin-export-v4 --abi v4 --planner pcdr_mixed \
  --terrain gap --level 5 --lifecycle walk --envelope parkour --cap 2.4 \
  --pointcloud-dr --scan-delay-ms 15 65
```

---

## 三、直连配置与首次 Orin 环境初始化（已有设备跳过 3.2）

### 3.1 工作站直连与临时 SSH 会话
1. 从 [`device.example`](device.example) 复制创建 `hardware/device.local`（不入库），填写真机直连网卡 `dev`、工作站地址 `src`、Orin 地址 `host`、Mid-360 地址 `lidar` 及已核实的 Orin Ed25519 指纹 `pin`，并确认 `~/.ssh/known_hosts` 已保存该主机公钥。
2. 在仓库根目录执行离线自检（不登录 Orin）：
   ```bash
   bash hardware/deploy.sh --check
   ```
3. 在**终端 A** 开启临时受控 SSH 主连接（最长保持 30 分钟，后续构建命令均复用该连接，操作完毕后回此窗口按 `Ctrl+C` 关闭）：
   ```bash
   bash hardware/deploy.sh lio_session
   ```

### 3.2 新 Orin 首次环境准备
- **系统前置依赖**（需预先装好，仓库脚本不改系统包）：ARM64 Ubuntu 20.04、Python 3.8（含 `venv` 与 `python3-dev`）、ROS 2 Foxy（含 `colcon`、`ament`、`rosidl`、`rclcpp`、`rclpy`、`tf2`、常用消息包与 `pcl_conversions`）、支持 C++17 的 `g++`、`CMake`、`Eigen3`、`PCL`、`zlib` 开发头文件、CUDA `11.4`（`11040`）、TensorRT `8.5.2.2`（含 `/usr/src/tensorrt/bin/trtexec` 与 `/usr/lib/python3.8/dist-packages/tensorrt`）。
- **初始化项目环境与固定第三方源码**：
  ```bash
  bash hardware/deploy.sh check_orin
  bash hardware/deploy.sh setup_project
  # 若机载 .venv 缺少 pip 则先执行：bash hardware/deploy.sh project_pip
  bash hardware/deploy.sh project_numpy
  # 仅新机首次执行（从 hardware/third_party 固定源码构建 FAST-LIO、Livox 消息包与私有 DDS）：
  bash hardware/deploy.sh
  bash hardware/deploy.sh project_check
  ```
- **部署原厂 SDK 2.0.2**：按 [`safety/README.md`](safety/README.md) 将校验后的 Unitree SDK `2.0.2` 解压至 Orin `/home/unitree/Go2W-Parkour/standalone-v1/authority-sdk-2.0.2`（保留软链接，构建脚本会自动校验整树哈希）。

---

## 四、模型导出与机载全链路构建

保持**终端 A** 的 `lio_session` 在线，在**终端 B**（工作站仓库根目录）依次执行：

### 4.1 导出 ONNX 并在 Orin 构建/核验 TensorRT 引擎
```bash
# 1. 默认导出 V3 双技能包。若已在第 2 节生成并核对同一目录，可跳过此步。
PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -B hardware/inference/export.py outputs/orin-export-v3

# 2. 本机白名单校验后上传至 Orin 构建 FP32 TensorRT 引擎，记下本次构建输出的包名
bash hardware/deploy.sh infer_build outputs/orin-export-v3

# 3. 安装校验器并在 Orin GPU 上逐模型比对导出参考输出（atol/rtol <= 1e-4 且 logits argmax 一致）
read -r -p "输入上一步输出的 trt- 包名 " PACKAGE
bash hardware/deploy.sh infer_setup "$PACKAGE"
bash hardware/deploy.sh infer_check "$PACKAGE"
```
详见 [`inference/README.md`](inference/README.md) 与 [`inference/interfaces.md`](inference/interfaces.md)。

### 4.2 构建恢复程序、感知控制依赖与版本绑定入口

`insert_build` 省略包名时绑定已固定的 V3 包 `trt-c9820579c0360052`。新构建的包名可能不同，下面显式传入第 4.1 节已核验的包名。选择 V4 时也须传入对应的 V4 包名。已安装的控制目录仍按原 `components` 清单加载，不会自动换包。

```bash
# 1. 构建被动阻尼与原厂恢复程序（输出 Verified /home/unitree/Go2W-Parkour/standalone-v1/damp-<DAMP_ID>）
bash hardware/deploy.sh damping_build

# 2. 构建独立起卧测试程序（输出 Verified /home/unitree/Go2W-Parkour/standalone-v1/stand-<STAND_ID>）
bash hardware/deploy.sh stand_build

# 3. 构建实时 OCC 采集器与 Python 控制策略依赖（输出 Verified .../control-<CTRL_ID>）
bash hardware/deploy.sh control_build field-build

# 4. 编译 C++ slot.so 并与上一步的 control-<CTRL_ID> 及获批 TensorRT 包生成三行 components 强绑定目录
#    输出：
#    Verified /home/unitree/Go2W-Parkour/standalone-v1/insert-<INSERT_ID>
#    Verified /home/unitree/Go2W-Parkour/standalone-v1/flat-<INSERT_ID>-<ADAPTER_ID>-<CTRL_ID>-<TRT_ID>
#    Verified /home/unitree/Go2W-Parkour/standalone-v1/onboard-<ID>/onboard.py
bash hardware/deploy.sh insert_build "$PACKAGE"
```
保留恢复和预检用的 `damp`、`stand` 目录名。第 4 步完成版本校验后原子更新 Orin 项目内唯一的 `loop.sh`。安装过程不启动控制。既有机载目录按内容复用，固定入口不扫描旧版本，不根据修改时间选包。

---

## 五、上机前只读预检（零电机写入）

上机接管前，先将机器人置于**平整地面标准折叠趴姿**，确认全程防坠有效（允许正常起卧和前进，失去支撑时能在撞地前承重），清空整个路线及停车、偏转余量。遥控交接的目标距离为 3 米，实际停车可能越过目标。确认左右 `>= 1.5 m` 无障碍，电量充足，遥控器开机且摇杆回中。

项目的[电量检查](control/damping/gate.hpp)接受 10% 至 100% 的读数，接管、起卧、行走、阻尼和手柄交还共用该范围。低于 10% 或高于 100% 会阻止交接，运行中会直接停发，机身可能下落。10% 是软件拦截线，不能据此判断剩余电量足够完成试验。现场按所用电池的原厂说明预留电量。

1. **检查原厂模式与底层控制权**（工作站终端 B，不释放模式、不下发指令）：
   ```bash
   bash hardware/deploy.sh safety_authority
   ```
   确认当前原厂处于 `form=1`、`name=[ai-w]`、`mode=5` 且 `writers=1`。
2. **12 秒实时 Mid-360 + FAST-LIO 静态感知诊断**（登录 Orin 交互终端，将 `<CTRL_DIR>`、`<HOST_IP>`、`<LIDAR_IP>` 换为实际值）：
   ```bash
   CTRL_DIR=/home/unitree/Go2W-Parkour/standalone-v1/control-<CTRL_ID>
   PYTHONPATH="$CTRL_DIR" /home/unitree/Go2W-Parkour/.venv/bin/python -Bu -c '
   from control.stream import live
   from perception.frames import floor_offset
   with live("<HOST_IP>", "<LIDAR_IP>", diagnostic=True) as s:
       s.wait()
       dz = floor_offset(s.rows)
       while True:
           try: s.receive()
           except EOFError: break
       print("OCC_DIAG_OK frames=", s.count, "floor_offset_m=", round(dz, 4), "zero_crc=", s.zeros)
   '
   ```
   确认输出 `OCC_DIAG_OK`、`zero_crc=0` 且折叠态 `floor_offset_m` 稳定在合理范围（约 `-0.25 ~ -0.04 m`）。
3. **（可选）独立起卧程序的只读预检**
   ```bash
   /home/unitree/Go2W-Parkour/standalone-v1/stand-<STAND_ID>/trial preflight
   ```
   确认返回码为 `0`（`mode=5`、`gate=none`）。原地起卧会写入电机指令，需另行授权，不属于只读预检。详见[独立起卧说明](control/stand/README.md)。

---

## 六、实机循环待命

### 6.1 固定启动命令

在电脑本机终端、仓库根目录运行。只在第 5 节预检通过、现场防坠和独立急停值守就位、已明确批准本次实走时启动。

```bash
bash hardware/deploy.sh loop
```

该命令检查直连网卡和固定的 SSH 指纹，使用交互终端登录 Orin。固定使用正前方 3 米、到场接管后自动起立、短按出发、人工交还、循环待命。兼容本机雷达零 CRC 点云，无法逐包校验。**每次会话必须手动确认屏幕上的授权词**，本次会话每一轮均适用。脚本不代填授权、不保存密码、不配置开机自启。

- 记下屏幕上的 `RUN_ID`。只认本次实时返回的 `WAIT_SITE_RISE_F1`。未出现或连接中断时，先查日志和控制权，禁止补按或重复启动。
- 电脑和安装脚本共用[版本计算逻辑](scripts/flat_release.bash)。安装成功后自动将包名写入不入库的 `hardware/loop.local`。没有该文件时沿用 `device.local` 中的 `loop_package` 或原 V3 包 `trt-c9820579c0360052`。修改会影响版本的源码后，先完成对应安装。版本不一致时停止，不能回退旧包。
- 从多入口版升级时，须先按第 4.2 节重新执行 `insert_build` 安装匹配版本。安装后也可在 Orin 直接运行 `bash ~/Go2W-Parkour/loop.sh`，作用相同。两处选一处启动。电脑无需另开安装用的 SSH 连接。
- 机载程序在独立终端运行。**关闭电脑窗口、Ctrl+C 或拔线都不能停止机载程序**。断开后电脑无法监看，手柄没有就绪提示。未确认状态时不操作。

### 6.1.1 到场交接

**接管和交还使用相同手势，每次都要重新输入。** 趴稳后摇杆回中、所有按键松开至少 1 秒，单独短按 F1 一次（40–1500 毫秒）并松开。间隔 0.1–3 秒后再次按住 F1，满 2 秒当场确认，随后松开。无需卡在 4 秒内松开。单独短按、单独长按均不交接。确认不会自动触发行走。

每轮确认组合手势没有其他绑定。3 米是目标距离，实际可能越过，须另留停车和偏转空间。

| 阶段 | 条件和行为 |
|---|---|
| `WAIT_SITE_RISE_F1` | 原厂 `ai-w` 保持控制，等待接管不设倒计时。到场前不建立本次定位、网格或目标。 |
| 到场申请 | 先确认平地、停车和偏转余量、起卧净空、全程防坠及独立急停。原厂趴稳，摇杆回中，松开所有按键至少 1 秒。按上述手势申请交接。提前按住不算。 |
| `SITE_REQUESTED` | 在原厂控制下初始化定位和网格。以到场趴姿朝向固定目标。保持回中。从第二次按住满 2 秒算起，须在 16 秒内进入释放步骤、20 秒内开始起立流程。一旦请求释放，任何中断都要重新核实控制权。 |
| `SITE_RISE_ARMED` | 确认独占写入、姿态和传感器正常，按键松开且回中持续 0.5 秒后自动开始起立流程。起立有延迟，全程保持净空。提前单按 F1 会忽略，跨过站稳时刻按住也不会出发。站稳就绪至少 0.5 秒后，单独短按 F1（40–1500 毫秒）并松开才出发。站立等待没有倒计时，电机持续承重，不会因等待而自动收腿。全程保留防坠和独立急停。未行走不能用手柄交还原厂。 |
| `WAIT_RETURN_F1` | 仅在实际执行过策略、确认停车、正常收腿卸力、指令回读一致、写入端关闭、感知退出后开放。等待交还不设倒计时，不自动恢复原厂。先确认机身稳定且有完整起立空间，再次回中、松键至少 1 秒，重新短按 F1 松开，再长按满 2 秒。确认后原厂可能在松手前开始恢复。 |
| 原厂交还 | 复查控制权空闲和无写入端，只请求一次恢复 `ai-w`。**原厂可能延迟自行起立**。确认原厂已恢复、机器人稳定且退路清空后才可遥控返回。仅收到请求或接口返回成功都不足以确认已恢复。 |

策略接管期间，普通按键、组合键、过早或过长的 F1 都不会启动运动或单独引起停发。松开所有按键后再输入新的短按。**L2+B 急停始终优先，即使同时按下其他键**。摇杆偏离回中、遥控反馈异常、姿态、电量、温度、断流和失权等保护仍生效。原厂控制期间的按键仍由原厂响应。三处等待取消倒计时不代表允许无人值守。

### 6.1.2 循环待命

1. 看到本次实时输出 `WAIT_SITE_RISE_F1` 后，原厂仍在控制。每轮按 6.1.1 的手势申请，单独短按或一直按住不能接管。目标由该轮到场趴稳时的位置和朝向重新计算。
2. 正常停车收腿后仍须主动交还。原厂可能延迟起立。交还请求成功后约用 16 秒检查原厂，随后重新加载模型并建立新一轮监听。手柄没有就绪提示。上一轮的短按、长按或提前操作不会排队。
3. 每次看到 `ROUND_OK` 表明该轮交还已确认；`ROUND_BEGIN` 仅表示准备。下一轮应等新的 `WAIT_SITE_RISE_F1`，并重新确认场地、防坠及独立急停。需要结束循环时在原厂待命阶段主动退出。保护停发、未行走、交还失败、急停或异常退出均不进入下一轮。
4. 结束待命和查看状态时，在电脑用下列命令，将 `RUN_ID` 换成本次编号。结束请求只在原厂待命时生效，已接受的交接仍须按本轮流程处理。不能用它急停。离场前确认日志出现 `LOOP_END` 和 `EXIT_OK`。历史等待记录不能证明当前就绪。

```bash
bash hardware/deploy.sh loop finish-loop RUN_ID
bash hardware/deploy.sh loop status RUN_ID
```

日志中的 `gesture=site` 表示接管，`gesture=return` 表示交还。[按键错误码](control/stand/README.md#交接日志)记录时长和中止原因。

未出发、保护停发、阻尼缓降、急停或超时均不会自动交还。未确认结果时先查本次日志和实际控制权，禁止盲目重试。若已发出恢复请求，即使最终核验失败，也要按可能自行起立处理。程序不能判断防坠架或独立急停是否有效。

### 6.2 行走与停发

- [Planner 与 OCC 对时](control/stand/README.md#planner-与-occ-对时)完成后进入行走。策略有 1 秒启动渐变，前后速度指令上限为 1.5 m/s。进入目标半径 0.5 米后等待相位过零，再减速并检查静止状态，最后收腿卸力。正常完成会记录 `stop=cycle_complete`。
- `motion` 表示运动反馈检查失败，具体项目见 [cycle.hpp](control/stand/cycle.hpp)。适用条件下执行约 1.5 秒阻尼后停写。程序收到 `L2+B` 或出现硬故障时可直接停写，机身可能失去支撑。软件停写无法替代独立急停和防坠。

---

## 七、试验结束与恢复原厂控制（`restore-only`）

程序不会自动恢复原厂运动服务。正常完成的循环允许按第 6.1.1 节另行手动确认交还。等待交还期间或原厂已经恢复时，禁止重复运行 `restore-only`。下列步骤仅限任务已退出、另行核实原厂尚未恢复且控制权空闲的情形。

1. 先在现场确认机器人已处于**稳定折叠趴姿、四轮/机身有稳固支撑、周围具备自动起立净空**（注意：恢复原厂 `ai-w` 服务后原厂固件可能会自动起立！）。
2. 在 Orin 交互终端单独运行恢复命令（核对 `ai-w`、唯一原厂发布者和实际姿态，可能延迟自动起立）：
   ```bash
   /home/unitree/Go2W-Parkour/standalone-v1/damp-<DAMP_ID>/trial restore-only
   ```
   若机器人因中途锁止停在半抬起姿态且需先用纯被动阻尼（全关节 `Kp=0, Kd=3`，最长 3 秒）辅助归位，请先确认吊带承托并参阅 [`control/damping/README.md`](control/damping/README.md) 中的 `from-vacant` 规程。
3. 若为安装另开了 `lio_session`，全部操作结束后在对应终端按 `Ctrl+C` 关闭临时 SSH 连接。

---

## 八、子模块文档索引

- **模型契约、V4/V3 特征拼接与换模流程**：[`inference/README.md`](inference/README.md) · [`inference/interfaces.md`](inference/interfaces.md)
- **平地状态机、双包络边界与阻尼缓降细节**：[`control/stand/README.md`](control/stand/README.md)
- **关节槽位映射与单步力矩/位置可行域投影**：[`control/lowlevel/README.md`](control/lowlevel/README.md)
- **被动阻尼与原厂 `ai-w` 恢复边界**：[`control/damping/README.md`](control/damping/README.md)
- **原厂 SDK `2.0.2` 校验与控制权观察工具**：[`safety/README.md`](safety/README.md)
