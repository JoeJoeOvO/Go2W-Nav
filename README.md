# Go2W-Nav · Skill Planner

本项目研究宇树 Go2W 如何复用同一组运动技能完成不同地形的导航。第一阶段固定 Gait 和 Climb，**每种地形独立训练一个 Planner**，在同类留出布局上验收。第二阶段用 16 地形 Mixed PPO 研究共享策略的训练冲突，BPO 暂未接入训练。

## 从哪里开始

- 直接使用 [V4 四技能通用奖励发布模型与实跑视频](models/planner/v4/README.md) 回放 16 地形共享四技能（`Rolling`、`Trot`、`Bound`、`Climb`）策略，或使用 [V3 双技能发布模型](models/planner/v3/README.md) 回放 16 个单地形策略、Mixed 共享策略及梅花桩补训策略。
- **真机部署（Jetson Orin + Livox Mid-360 + Unitree SDK 2.0.2）与 1:1 原生 C++ 闭环 MuJoCo Sim2Sim**，直接阅读[第 3 节](#3-真机部署与-11-闭环-sim2sim)和完整操作手册 [hardware/README.md](hardware/README.md)。
- 使用现有技能训练导航策略，直接阅读[第 2 节](#2-planner-训练)和[任务、接口与验收协议](docs/planner.md)。
- 复现技能训练见[第 1 节](#1-技能训练)。底层训练、执行器、单技能回放和原始参考轨迹沿用 Go2W-Nav。
- 旧版动作采集、AE、Conditional Flow 和潜空间导航实验见 [LatentAction 分支](https://github.com/JoeJoeOvO/Go2W-Nav/tree/LatentAction)。

## Planner 如何控制机器人

每 100 ms，Planner 读取 Mid-360 局部占据栅格、当前本体状态、目标相对位置和扫描位姿差，选择一个技能并生成该技能的命令。接下来的五个 20 ms 控制步中，冻结的技能 Actor 分别读取实时本体状态并输出 16 维动作。每步进行四次物理仿真。

每次只显示当前关的目标。以高台为例，机器人进入台顶目标范围并触及台面后，目标切到远端地面。只有完成两关才记一次成功。奖励由运动和通关结果决定，不给特定技能、步态或切换行为加分。

## 安装

准备好可运行的 Isaac Lab、Isaac Sim 和 NVIDIA GPU 后，在对应的 Python 环境中安装项目。

```bash
git clone https://github.com/JoeJoeOvO/Go2W-Nav.git
cd Go2W-Nav
python -m pip install -e . --no-deps
python -m pip install PyYAML imageio imageio-ffmpeg pillow
```

基础依赖见 `pyproject.toml`。下文命令均在仓库根目录运行。每次运行请使用新的输出目录，环境数可按显存调整。录像需要 ImageIO、FFmpeg 和 Pillow。

## 工程目录

| 路径 | 职责 |
| --- | --- |
| [terrain_free_loco](src/go2w_nav/terrain_free_loco/) 和 [common](src/go2w_nav/common/) | Skill 训练、单技能回放、机器人资产、执行器与底层强化学习。 |
| [planner](src/go2w_nav/planner/) | 融合策略网络、技能选择、指令转换和冻结 Actor 的执行状态。 |
| [perception](src/go2w_nav/perception/) | Mid-360 射线、噪声、滑窗栅格、延迟、位姿补偿和视觉编码。 |
| [tasks](src/go2w_nav/tasks/) | Isaac Lab 环境、地形、导航点、课程、物理奖励、终止与评估。 |
| [algorithms](src/go2w_nav/algorithms/) | 决策采样、SMDP 优势估计、Hybrid PPO、分布式同步和检查点。 |
| [configs/planner](configs/planner/) | 公共参数与 16 份地形配置，详见[覆盖规则](docs/planner.md#配置与复现)。 |
| [hardware](hardware/) 和 [scripts/hardware](scripts/hardware/) | Orin 真机部署（FAST-LIO + OCC、ONNX/TensorRT 导出核验、500 Hz C++ `Guard/Cycle` 安全伺服）与 1:1 MuJoCo 闭环 Sim2Sim，详见[机载部署手册](hardware/README.md)。 |
| [tests](tests/) | 按模块组织的回归测试（含机载 C++ / Python 3.8 / Sim2Sim 回归），结果见[验证记录](docs/validation.md)。 |

Skill 训练与回放使用 [scripts/skill](scripts/skill/)，Planner 训练、评估与回放使用 [scripts/planner](scripts/planner/)。旧命令中的 `scripts/*.py` 需改为对应子目录下的路径。训练数据、冻结模型与历史归档见[输出目录](docs/output_layout.md)。

## 已发布模型与快速回放

仓库在 [models/skills/](models/skills/) 提供以下权重。下表路径均相对于该目录。

| 模型 | 检查点 |
| --- | --- |
| Gait | `gait/model_005000.pt` |
| Climb（新 Planner） | `climb/model_005000.pt` |
| Jump（独立技能和旧模型回放） | `jump/model_006000.pt` |

**新版 Planner 需要自行训练。** 使用[第 2 节](#2-planner-训练)的命令生成检查点，再进行导航评估或回放。

```bash
python scripts/skill/play_gait.py --checkpoint models/skills/gait/model_005000.pt
python scripts/skill/play_climb.py --checkpoint models/skills/climb/model_005000.pt
python scripts/skill/play_jump.py --checkpoint models/skills/jump/model_006000.pt
```

技能回放默认提供手动控制，添加 `--sweep --cycles 1` 可遍历指令。

### 技能权重来源

[旧批次最终权重、配置和逐轮指标](artifacts/skills/20261213_2bfd667/README.md)包含 Gait、Rough 预训练、Climb 混训和 Jump 四个阶段。训练使用提交 `2bfd667`，地形摩擦系数为 **1.0**。当前 `models/skills/` 中的 Gait 5000 轮和 Jump 6000 轮来自提交 `6f42c9a` 的训练批次，地形摩擦系数为 **0.8**。Climb 5000 的来源见[独立校验记录](models/skills/climb/provenance.json)，4500 及其原始记录保存在 [历史归档](artifacts/skills/climb_4500/)。

## 1. 技能训练

三个技能独立训练，Climb 分为 Rough 预训练和 Rough / 高台混合训练两阶段。

```bash
python scripts/skill/train_skill.py \
  --task Go2W-Nav-Gait-v0 --num-envs 4096 --updates 5000 \
  --seed 42 --headless --output outputs/gait/run01

python scripts/skill/train_skill.py \
  --task Go2W-Nav-Climb-Pretrain-v0 --num-envs 4096 --updates 5000 \
  --seed 42 --headless --output outputs/climb/pretrain01

python scripts/skill/train_skill.py \
  --task Go2W-Nav-Climb-v0 \
  --pretrain-checkpoint outputs/climb/pretrain01/model_005000.pt \
  --num-envs 4096 --updates 5000 --seed 42 --headless \
  --output outputs/climb/run01

python scripts/skill/train_skill.py \
  --task Go2W-Nav-Jump-v0 --num-envs 4096 --updates 6000 \
  --seed 42 --headless --output outputs/jump/run01
```

回放时将 `--checkpoint` 换为对应训练输出。各技能使用 Unitree 执行器。技能回放的名义接触摩擦固定为 0.64，Planner 回放与训练、评估一样，在环境启动时随机采样，名义接触摩擦范围为 [0.40, 1.00]。比较回放结果前请核对[接触摩擦配置](docs/training.md#技能与-planner-的接触摩擦)。

## 2. Planner 训练

单地形与 Mixed 共用 Gait、Climb 双技能 Planner。Gait 下的 Bound 可用于跨越障碍，实际步态由策略决定。每次运行需要新的输出目录。首次使用推荐先以小批量跑通闭环，再按显存提高并行度。

```bash
python scripts/planner/train_planner.py --headless --device cuda:0 \
  --terrain high_platform --num-envs 16 --iterations 1 --epochs 1 \
  --batch-size 128 --output outputs/planner/skill_v2/platform_check

python scripts/planner/train_planner.py --headless --device cuda:0 \
  --terrain gap --num-envs 160 --iterations 1000 --seed 42 \
  --output outputs/planner/gait_climb/single/gap
```

从下表选择一个 `--terrain`。`--config` 支持 [YAML 地形配置](configs/planner/terrains/) 和 JSON 覆盖参数，例如 `{"terrain":"high_platform","reward":{"progress":0.8}}`，每次运行的实际参数写入 `config.json`。正式对照需固定奖励与任务预算。

| 任务 | 参数 |
| --- | --- |
| 高台、沟壑、低通道 | `high_platform`、`gap`、`low_pass` |
| 粗糙地面、方块 | `random_rough`、`boxes` |
| 上楼、下楼 | `pyramid_stairs_inv`、`pyramid_stairs` |
| 上坡、下坡 | `hf_pyramid_slope_inv`、`hf_pyramid_slope` |
| 平地、横杆、侧斜坡落脚跳 | `flat`、`bar`、`slanted_landing` |
| 梅花桩、巨石攀爬 | `stepping_stones`、`boulder` |
| 双独木桥、密集柱群 | `double_bridge`、`obstacle_field` |

- 默认使用连续 Gait 指令。新训练加 `--categorical-gait` 可以单独学习 Rolling、Trot、Bound 分类，底层仍使用同一个 Gait Actor。
- 默认使用 4 维扫描位姿差。`--no-scan-delta` 用于新训消融。`--pointcloud-dr` 开启点云扰动和默认 1–2 个底层步延迟。`--vision-delay 1 2` 可以独立设置延迟。
- 新训练默认 `--horizon 24 --lookahead 0`。采样缓存按每通道每体素 1 bit 无损打包，优先保存在 GPU，`--cpu-occ` 可指定主存。显存不足时还可调低 `--batch-size`、`--num-envs` 或配置中的 `sensor_batch_size`。

### 16 地形 Mixed PPO

`--mixed16` 在每张卡上等分环境，每卡 8192 个环境对应每类 512 个。16 类使用各自的地形配置和独立课程，所有样本共同更新一个双技能策略。环境数需为 16 的倍数。分地形指标写入 `terrains/<地形 ID>/metrics.jsonl`。多卡运行时由 `rank0/` 写入汇总结果，`--num-envs` 和 `--batch-size` 按每卡指定。

```bash
RUN=outputs/planner/gait_climb/mixed1024
python scripts/planner/train_planner.py --headless --device cuda:0 --mixed16 \
  --num-envs 8192 --iterations 1000 --seed 42 --output "$RUN"
python scripts/planner/evaluate_planner.py --headless --resume "$RUN/last.pt" \
  --eval-family gap --level 5 --nav-level 5 --num-envs 32 --output "$RUN-gap-val"
python scripts/planner/play_planner.py --root outputs/planner/gait_climb --mixed 1024 --terrain gap
```

四卡训练时，下例每次更新使用全局 16,384 个样本。每卡以 1,024 个样本为一块累积梯度。每个地形在四卡合计 2,048 个环境。

```bash
torchrun --standalone --nproc-per-node=4 scripts/planner/train_planner.py \
  --headless --distributed --mixed16 --num-envs 8192 --iterations 2000 --seed 42 \
  --batch-size 4096 --microbatch-size 1024 --output outputs/planner/mixed16384
```

多卡续训保留卡数，使用 `--distributed --mixed16 --resume <包含各 rank 目录的批次路径>`。单卡 Mixed 续训加 `--mixed16 --resume "$RUN/last.pt"`，使用单独的输出目录。旧三技能权重可用于评估和回放。新双技能训练请从头启动或使用匹配的双技能权重续训。

### 续训、评估和回放

在 Isaac Lab 环境下运行 `python scripts/planner/play_planner.py` 打开[交互回放面板](docs/planner.md#planner-交互回放)。优先读取本地训练归档，找不到可用批次时读取 `models/planner/v3/`。右侧可切换地形、模型、轮次、地形等级和导航等级。也可以直接打开单地形权重。

```bash
python scripts/planner/play_planner.py --checkpoint outputs/planner/gait_climb/single/gap/last.pt
```

续训继承原地形、模型结构和课程状态，`--iterations` 为新增轮数。评估固定等级，默认使用验证集和确定性动作。每个环境分别完成 `--eval-attempts` 次，达到步数上限后剩余尝试记作未完成。

```bash
RUN=outputs/planner/gait_climb/single/gap
python scripts/planner/train_planner.py --headless --resume "$RUN/last.pt" \
  --iterations 100 --output "$RUN-continue"
python scripts/planner/evaluate_planner.py --headless --resume "$RUN/last.pt" \
  --num-envs 32 --eval-level 2 --eval-split validation --eval-attempts 3 \
  --output "$RUN-val-L2"
python scripts/planner/play_planner.py --headless --resume "$RUN/last.pt" \
  --level 2 --steps 300 --video --output "$RUN-replay"
```

带 `--output` 的回放命令用于导出轨迹或录像。无 Planner 权重时可以用固定命令验证执行接口。以下命令在平地验证 Gait 的 Bound 步态，不能作为学习策略成绩。

```bash
python scripts/planner/play_planner.py --headless --terrain flat --calibrate bound \
  --steps 60 --video --output outputs/planner/skill_v2/bound_probe
```

### 单服务器多卡

```bash
torchrun --standalone --nproc-per-node=4 scripts/planner/train_planner.py \
  --headless --distributed --terrain gap --num-envs 160 \
  --iterations 1000 --output outputs/planner/skill_v2/gap_ddp
```

`--num-envs` 为每卡数量。各进程写入 `rankN/`，总指标在 `rank0/`。多卡续训指定整个运行目录，单卡评估指定 `rank0/last.pt`。多卡示例需要在目标服务器另行验证。

## 3. 真机部署与 1:1 闭环 Sim2Sim

机载架构位于 [hardware/](hardware/)，采用 **10 Hz 隔离感知与规划 → 50 Hz 单技能硬路由与轨迹监督（Python 无电机写柄）→ 500 Hz C++ `Guard/Planner/Cycle` 独占 CycloneDDS 伺服** 的三频闭环设计，默认导出并绑定 **V4 四技能包**（`rolling / trot / bound / climb` + `mixed` + `pcdr_mixed`，兼容 `--abi v3`）。

### 3.1 上机前本地 MuJoCo 闭环 Sim2Sim 验收

无需连接真机或启动 Isaac Lab，在含 `mujoco` 与 `onnxruntime` 的 Python 环境即可直接编译并驱动真机同一套 500 Hz C++ `Guard/Planner/Cycle` 状态机完成闭环预检：

```bash
# 1. 导出 V4 部署包并运行真机完整周期（折叠趴姿双帧 -> 首次 F1 起立 -> 二次 F1 1.0 m 行走 -> 驻车 -> 回蹲卸力）
python scripts/hardware/run_sim2sim.py \
  --package outputs/orin-export-v4 --abi v4 --terrain flat --flat-distance 1.0 \
  --use-flat-precheck-goal --lifecycle full --envelope strict_flat --cap 1.5

# 2. 故障保护预检：运行态 veto 触发 1.5 s（750 包）粘性阻尼 vs L2+B 硬急停 0 包瞬时停写
python scripts/hardware/run_sim2sim.py \
  --package outputs/orin-export-v4 --terrain flat --flat-distance 2.5 \
  --inject-fault-at-step 25 --inject-fault-type veto
python scripts/hardware/run_sim2sim.py \
  --package outputs/orin-export-v4 --terrain flat --flat-distance 2.5 \
  --inject-fault-at-step 25 --inject-fault-type estop

# 3. 越障包络与异步点云延迟校验（显式开启 parkour 包络 + PCDR 15–65 ms 扫描延迟）
python scripts/hardware/run_sim2sim.py \
  --package outputs/orin-export-v4 --planner pcdr_mixed \
  --terrain gap --level 5 --lifecycle walk --envelope parkour --cap 2.4 \
  --pointcloud-dr --scan-delay-ms 15 65
```

### 3.2 Orin 构建与实机运行速览

配置 `hardware/device.local` 并开启临时连接 `bash hardware/deploy.sh lio_session` 后，在工作站仓库根目录依次构建并绑定版本：

```bash
# 1. 离线导出 ONNX + 参考样本并在 Orin 构建/核验 FP32 TensorRT 引擎（V4 默认包名 trt-498f8165633b76d4）
PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -B hardware/inference/export.py outputs/orin-export-v4
bash hardware/deploy.sh infer_build outputs/orin-export-v4
bash hardware/deploy.sh infer_setup trt-498f8165633b76d4
bash hardware/deploy.sh infer_check trt-498f8165633b76d4

# 2. 构建原厂恢复、独立起卧、实时感知控制依赖与四摘要强绑定的平地控制入口
bash hardware/deploy.sh damping_build
bash hardware/deploy.sh stand_build
bash hardware/deploy.sh control_build field-build
bash hardware/deploy.sh insert_build trt-498f8165633b76d4
```

现场防坠吊带准备、只读预检、交互终端 `flat.run_once(..., site_confirmed=True)` 双次 `F1` 操作规程以及试验后交还原厂 `ai-w` 的完整步骤，请严格遵照 **[Go2W 机载部署手册（hardware/README.md）](hardware/README.md)** 执行。
