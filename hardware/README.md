# Go2W 机载部署与闭环 Sim2Sim 使用手册

从仓库根目录使用 [`deploy.sh`](deploy.sh)。本目录包含 Jetson Orin 环境初始化、Livox Mid-360 + FAST-LIO 实时局部占据栅格（OCC）、V4 四技能 / V3 双技能 ONNX 导出与 TensorRT 推理、500 Hz 原生 C++ 安全状态机与阻尼保护、原厂模式恢复，以及直接编译真机 C++ 状态机头文件的 **1:1 MuJoCo 200 Hz 闭环 Sim2Sim（[`sim2sim/`](sim2sim/)）**。

> **安全前提**：实机电机控制具有物理风险。所有带电机写入的入口均**无开机自启、无后台常驻、无自动重跑**，必须在**专人现场监护、全程可靠防坠吊带保护、四轮着地且机身升降平移净空充足、专人手持原厂遥控器随时可按 `L2+B` 急停**的条件下通过交互终端单次授权执行。

---

## 一、部署链路架构速览

1. **三频解耦与写权隔离**：
   - **10 Hz 隔离感知（C++ `occ_record`）**：在 `ROS_LOCALHOST_ONLY=1`、`ROS_DOMAIN_ID=67` 下配对 Mid-360 点云与 FAST-LIO 里程计，过滤 Livox 三组低置信度标签，`>= 8 m` 回波雕刻 `< 8 m` 自由空间（`1`），融合关键帧（`2`）与当前命中（`3`）输出 `18×32×48` 网格，经私有 `SOCK_SEQPACKET` 单向推送给 Python。
   - **10 Hz 规划 + 50 Hz 单技能硬路由（Python，无 DDS 写柄）**：每 100 ms 由 `Planner` 选定唯一技能并由 `scan_delta` 补偿异步扫描延迟；每 20 ms **仅推理当前激活的那 1 个冻结 Skill Actor**（其余 3 个不执行），经 1.0 s 启动渐变、周期相位过零二维限斜率（`<= 2.8 m/s²`）驻车与单步 PD/关节限位重检后回复一次性 `token`。
   - **500 Hz（2 ms）原生伺服（C++ `Guard/Planner/Cycle`）**：唯一持有 CycloneDDS `rt/lowcmd` 写柄，强制核验 20 ms 递增反馈 tick、唯一发布者、订阅数 `>= 2`、CRC32 与逐包回读 echo。
2. **两级故障保护（[`control/stand/gate.hpp`](control/stand/gate.hpp)）**：
   - **白名单运行态 veto**（扫描/推理超时、跟踪误差、行走时限等，且活动轨迹处于 `align / rise / hold / lower` 抬起阶段、无硬故障）：单次不可重入进入 **1.5 s（750 包）粘性阻尼缓降**（腿 `Kp=0, Kd=4`，轮 `Kp=0, Kd=1`），首包等待新递增 tick，到期停写并执行有界尾包 echo 校验。
   - **硬急停与硬件异常**（遥控器 `L2+B`、电机掉模式/超温 `>=60°C`/非有限 `q,dq,tau`、手柄失联、失权、echo 丢失）：置黏着位 `hard_fault` **0 阻尼包立即停写**。
3. **四摘要强绑定**：Orin 项目根目录固定为 `/home/unitree/Go2W-Parkour`。构建产物按内容 SHA-256 寻址，平地运行目录通过三行 `components` 清单强绑定 `control-<id>`、`insert-<id>` 与 `trt-<id>`，启动前双向核验。

---

## 二、上机前本地 MuJoCo 1:1 闭环 Sim2Sim 预检

任何权重或控制代码变更后，上机前先在工作站跑通原生 500 Hz C++ 状态机闭环验收（`full` 模式直接用 `g++` 编译真机 `gate.hpp / planner.hpp / cycle.hpp`）：

```bash
# 1. 严格平地包络完整实机周期（折叠趴姿双帧测高 -> F1 起立 -> F1 行走 1.0 m -> 相位过零驻车 -> C++ 收腿卸力）
python scripts/hardware/run_sim2sim.py \
  --package outputs/orin-export-v4 --abi v4 --terrain flat --flat-distance 1.0 \
  --use-flat-precheck-goal --lifecycle full --envelope strict_flat --cap 1.5

# 2. 原生 C++ 故障分级验收（运行态 veto 完整 749–750 包阻尼 vs L2+B / 断 echo 0 包瞬停）
python scripts/hardware/run_sim2sim.py \
  --package outputs/orin-export-v4 --terrain flat --flat-distance 2.5 \
  --inject-fault-at-step 25 --inject-fault-type veto
python scripts/hardware/run_sim2sim.py \
  --package outputs/orin-export-v4 --terrain flat --flat-distance 2.5 \
  --inject-fault-at-step 25 --inject-fault-type estop
python scripts/hardware/run_sim2sim.py \
  --package outputs/orin-export-v4 --terrain flat --flat-distance 2.5 \
  --inject-fault-at-step 0 --inject-fault-type no_echo

# 3. 复杂地形与异步扫描延迟校验（显式开启 parkour 宽包络 + PCDR 15–65 ms 扫描延迟）
python scripts/hardware/run_sim2sim.py \
  --package outputs/orin-export-v4 --planner pcdr_mixed \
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
# 1. 工作站离线导出（默认导出 V4 四技能包共 6 个模型；若需旧版双技能包请加 --abi v3）
PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -B hardware/inference/export.py outputs/orin-export-v4

# 2. 本机白名单校验后上传至 Orin 构建 FP32 TensorRT 引擎，记下输出的包名 PACKAGE（当前默认 V4 为 trt-498f8165633b76d4）
bash hardware/deploy.sh infer_build outputs/orin-export-v4

# 3. 安装校验器并在 Orin GPU 上逐模型比对导出参考输出（atol/rtol <= 1e-4 且 logits argmax 一致）
PACKAGE=trt-498f8165633b76d4
bash hardware/deploy.sh infer_setup "$PACKAGE"
bash hardware/deploy.sh infer_check "$PACKAGE"
```
详见 [`inference/README.md`](inference/README.md) 与 [`inference/interfaces.md`](inference/interfaces.md)。

### 4.2 构建恢复程序、感知控制依赖与版本绑定入口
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
bash hardware/deploy.sh insert_build "$PACKAGE"
```
> 记录第 1、2、4 步打印的 `damp-<DAMP_ID>`、`stand-<STAND_ID>`、`insert-<INSERT_ID>` 与 `flat-<...>` 完整路径；旧版本目录会保留在设备上互不覆盖。

---

## 五、上机前只读预检（零电机写入）

上机接管前，先将机器人置于**平整地面标准折叠趴姿**，挂好防坠吊带（留出起立与 1 m 前进余量但防止触地摔落），确认正前方 `>= 2.5 m`、左右 `>= 1.5 m` 无障碍，电量 `>= 20%`，遥控器开机且摇杆回中。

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
3. **（可选）独立起卧只读预检 / 原地起卧验证**：
   ```bash
   /home/unitree/Go2W-Parkour/standalone-v1/stand-<STAND_ID>/trial preflight
   ```
   确认返回码为 `0`（`mode=5`、`gate=none`）。首次上机建议先单独跑一次无行走的原地起卧 `/home/unitree/Go2W-Parkour/standalone-v1/stand-<STAND_ID>/trial supported-cycle-once`（按 `F1` 触发 6 s 起立 → 2 s 站稳 → 7.6 s 收腿卸力），详情见 [`control/stand/README.md`](control/stand/README.md)。

---

## 六、实机受监督单次运行（`flat.run_once` 双次 `F1` 规程）

### 6.1 启动命令（必须在 Orin 交互终端 TTY 下执行）
将 `<FLAT_DIR>` 换为 `insert_build` 输出的 `flat-<...>` 目录（其下的 `components` 已固定绑定对应的 `control-<CTRL_ID>`、`insert-<INSERT_ID>` 与 `trt-<TRT_ID>`），确认现场安全后执行：

```bash
FLAT_DIR=/home/unitree/Go2W-Parkour/standalone-v1/flat-<INSERT_ID>-<ADAPTER_ID>-<CTRL_ID>-<TRT_ID>
readarray -t COMP < "$FLAT_DIR/components"
CTRL_DIR="${COMP[0]}"
SLOT_DIR="${COMP[1]}"

PYTHONPATH="$CTRL_DIR" /home/unitree/Go2W-Parkour/.venv/bin/python -Bu -c "
import runpy
mod = runpy.run_path('$FLAT_DIR/flat.py')
res = mod['run_once'](
    '$SLOT_DIR',
    '<HOST_IP>',
    '<LIDAR_IP>',
    site_confirmed=True,
    allow_zero_once=False,
)
print('TRIAL_RESULT', res)
"
```

### 6.2 现场操作与状态演进时间线
1. **启动双向核验与接管准备**：
   - 程序获取 `shadow.lock` 独占锁，核验 `components` 三项版本绑定、`slot.so` SHA-256 及 `slot_configure(0)`（严格平地保守包络），加载并核验 TensorRT 引擎，采集折叠趴姿前两帧扫描锁定正前方 **1.0 m** 平地目标，随后释放原厂 `ai-w` 模式并确认独占 `rt/lowcmd` 后打印：
     `WAIT_F1 time_limit_s=60 no_output_yet=1`
2. **第 1 次短按并松开遥控器 `F1`（触发受控起立）**：
   - 看到 `WAIT_F1` 后等待 `>= 0.5 s`，短按 `F1`（按下时长 `40–1500 ms` 后松开，其余按键与摇杆保持静止）。
   - C++ `Cycle` 执行 `0.6 s` 被动稳定 → `1.5 s` 对齐 → `2.0 s` 五次曲线起立 → `2.0 s` 保姿，确认连续站稳 `>= 0.5 s` 后进入 `segment 1`（`Planner::ready`）。
   - 若进入 `ready` 后 **15 秒内不按第 2 次 `F1`**，机器人将自动平稳收腿趴回地面并安全退出。
3. **第 2 次短按并松开遥控器 `F1`（触发策略行走）**：
   - 看到 `gate 4 segment 1`（站稳就绪）后等待 `>= 0.5 s`，再次短按并松开 `F1`。
   - C++ 在确认最新扫描 `< 12 ms` 后切入 `segment 3`（`Planner::moving`）：策略执行 **1.0 s（50 拍）启动渐变**向前行走（前后指令上限 `1.5 m/s`、倾角 `< 30°`、单步 PD 包络 `<= 23.5 / 35 Nm`、行走总预算 `12 s`）。
4. **自动相位过零驻车与收腿退出**：
   - 进入目标 `0.5 m` 半径后，`Parking` 等待周期步态相位过零切入 `Rolling`，按 `<= 2.8 m/s²` 三次曲线平滑减速并混合回标准站姿；观测到连续 `0.4 s` 满足静止站姿（`|q - stand| < 0.28 rad`、`|dq| <= 0.38`、`gyro < 0.14`）后交回 C++ `descent.begin_parked()` 执行 `7.6 s` 收腿、`0.8 s` 卸力与 `0.5 s` 被动阻尼，打印 `stop=cycle_complete` 与 `TRIAL_RESULT` 后退出（返回码 `0`）。
5. **随时紧急停机**：
   - **遥控器同时按下 `L2 + B`（最高优先级硬急停）**：任何阶段（含行走与阻尼缓冲期间）立即置 `hard_fault`、**0 阻尼包瞬时切断全部电机写入**，请确保防坠吊带可靠承托机身。
   - **终端 `Ctrl+C`（`SIGINT`）**：同样作为 `host_stop` 硬停机立即停止写入。
   - **软件运行态 veto**（如扫描延迟超 `165/170/185 ms`、推理超 `20 ms`、姿态或包络触限）：若机身处于抬起相位且无硬故障，自动执行 **1.5 s（750 包）粘性阻尼缓降**后停写退出。

---

## 七、试验结束与恢复原厂控制（`restore-only`）

无论是正常完成（`stop=cycle_complete`）还是异常锁止退出，程序**绝不会自动恢复原厂运动服务**。

1. 先在现场确认机器人已处于**稳定折叠趴姿、四轮/机身有稳固支撑、周围具备自动起立净空**（注意：恢复原厂 `ai-w` 服务后原厂固件可能会自动起立！）。
2. 在 Orin 交互终端单独运行恢复命令（观测约 16 秒直至原厂 `mode=5` 与单发布者恢复正常）：
   ```bash
   /home/unitree/Go2W-Parkour/standalone-v1/damp-<DAMP_ID>/trial restore-only
   ```
   若机器人因中途锁止停在半抬起姿态且需先用纯被动阻尼（全关节 `Kp=0, Kd=3`，最长 3 秒）辅助归位，请先确认吊带承托并参阅 [`control/damping/README.md`](control/damping/README.md) 中的 `from-vacant` 规程。
3. 全部操作结束后，回到工作站**终端 A** 按 `Ctrl+C` 关闭 `lio_session` 临时 SSH 连接。

---

## 八、子模块文档索引

- **模型契约、V4/V3 特征拼接与换模流程**：[`inference/README.md`](inference/README.md) · [`inference/interfaces.md`](inference/interfaces.md)
- **平地状态机、双包络边界与阻尼缓降细节**：[`control/stand/README.md`](control/stand/README.md)
- **关节槽位映射与单步力矩/位置可行域投影**：[`control/lowlevel/README.md`](control/lowlevel/README.md)
- **被动阻尼与原厂 `ai-w` 恢复边界**：[`control/damping/README.md`](control/damping/README.md)
- **原厂 SDK `2.0.2` 校验与控制权观察工具**：[`safety/README.md`](safety/README.md)
