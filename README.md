# Go2W-Nav · Skill Planner

本项目研究宇树 Go2W 如何复用同一组运动技能完成不同地形的导航。第一阶段固定 Gait 和 Climb，**每种地形独立训练一个 Planner**，在同类留出布局上验收。第二阶段用 16 地形 Mixed PPO 研究共享策略的训练冲突，BPO 暂未接入训练。

## 从哪里开始

- 回放 [V3 双技能 Planner](models/planner/v3/README.md)，可选择 16 个单地形策略、Mixed 共享策略或梅花桩补训策略。[V4 四技能模型和视频](models/planner/v4/README.md)用于兼容性验证和对照。
- 查看 [06 同类算法对比](comparisons/README.md)和 [Go2 跨地形动作重叠实验](comparisons/06_1_go2_rough/README.md)。
- **真机部署（Jetson Orin + Livox Mid-360 + Unitree SDK 2.0.2）与 1:1 原生 C++ 闭环 MuJoCo Sim2Sim**，直接阅读[第 3 节](#3-真机部署与-11-闭环-sim2sim)和完整操作手册 [hardware/README.md](hardware/README.md)。
- 使用现有技能训练导航策略，直接阅读[第 2 节](#2-planner-训练)和[任务、接口与验收协议](docs/planner.md)。
- 复现技能训练见[第 1 节](#1-技能训练)。底层训练、执行器、单技能回放和原始参考轨迹沿用 Go2W-Nav。
- 旧版动作采集、AE、Conditional Flow 和潜空间导航实验见 [LatentAction 分支](https://github.com/JoeJoeOvO/Go2W-Nav/tree/LatentAction)。

## Planner 如何控制机器人

每 100 ms，Planner 读取 Mid-360 局部占据栅格、当前本体状态、目标相对位置和扫描位姿差，选择一个技能并生成该技能的命令。接下来的五个 20 ms 控制步中，冻结的技能 Actor 分别读取实时本体状态并输出 16 维动作。每步进行四次物理仿真。

新训练从起步到结束只给出最终目标。以高台为例，机器人始终看到远端地面上的终点，自行选择上台位置。任一车轮有效接触台顶区域即算通过，每个轮子首次接触该区域各得 0.1 分，随后须在终点范围内停稳。奖励由运动和通关结果决定，不给特定技能、步态或切换行为加分。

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
| [comparisons](comparisons/README.md) | 06 维护的对比实验，按研究主题保存代码、图表、结果和复现说明。 |
| [models](models/) | 发布的技能权重、Planner 检查点及来源记录。 |
| `outputs/` | 本地训练与回放产物，包括三个技能的训练记录、Planner V3 归档和演示视频。Git 忽略此目录。 |
| [tests](tests/) | 按模块组织的回归测试（含机载 C++ / Python 3.8 / Sim2Sim 回归），结果见[验证记录](docs/validation.md)。 |

Skill 训练与回放使用 [scripts/skill](scripts/skill/)，Planner 训练、评估与回放使用 [scripts/planner](scripts/planner/)。旧命令中的 `scripts/*.py` 需改为对应子目录下的路径。训练数据、冻结模型与历史归档见[输出目录](docs/output_layout.md)。

## 已发布模型与快速回放

仓库在 [models/skills/](models/skills/) 提供以下权重。下表路径均相对于该目录。

| 模型 | 检查点 |
| --- | --- |
| Gait | `gait/model_005000.pt` |
| Climb（新 Planner） | `climb/model_005000.pt` |
| Jump（独立技能和旧模型回放） | `jump/model_006000.pt` |

**直接回放 V3**。以下两条命令分别加载 Gap 单地形策略和 Mixed 共享策略，只需仓库里的发布权重。已发布的 V3 权重按保存的到点规则回放。若要验证新的终点停车要求，请按[第 2 节](#2-planner-训练)重新训练。

```bash
python scripts/planner/play_planner.py --root models/planner/v3 --terrain gap --iteration 500
python scripts/planner/play_planner.py --root models/planner/v3 --mixed 16384 --terrain gap --iteration 2000
```

单独回放底层技能时，选择对应的命令。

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

单地形与 Mixed 仅训练 V3 双技能 Planner（Gait、Climb）。新训练默认要求终点停车。机身须在终点半径内连续 15 个控制步（0.30 s）保持水平速率低于 0.2 m/s，同时保持四轮有效支撑、姿态合格且竖直速度绝对值低于 0.3 m/s。通过中间区域无需停车。V4 可评估、回放和部署，不能续训。Gait 下的 Bound 可用于跨越障碍，实际步态由策略决定。每次运行需要新的输出目录。首次使用推荐先以小批量跑通闭环，再按显存提高并行度。

```bash
python scripts/planner/train_planner.py --headless --device cuda:0 \
  --terrain high_platform --num-envs 16 --iterations 1 --epochs 1 \
  --batch-size 128 --output outputs/planner/PPO/gait_climb/platform_check

python scripts/planner/train_planner.py --headless --device cuda:0 \
  --terrain gap --num-envs 160 --iterations 1000 --seed 42 \
  --output outputs/planner/PPO/gait_climb/single/gap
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
RUN=outputs/planner/PPO/gait_climb/mixed1024
python scripts/planner/train_planner.py --headless --device cuda:0 --mixed16 \
  --num-envs 8192 --iterations 1000 --seed 42 --output "$RUN"
python scripts/planner/evaluate_planner.py --headless --resume "$RUN/last.pt" \
  --eval-family gap --level 5 --nav-level 5 --num-envs 32 --output "$RUN-gap-val"
python scripts/planner/play_planner.py --root outputs/planner/PPO/gait_climb --mixed 1024 --terrain gap
```

四卡训练时，下例每次更新使用全局 16,384 个样本。每卡以 1,024 个样本为一块累积梯度。每个地形在四卡合计 2,048 个环境。

```bash
torchrun --standalone --nproc-per-node=4 scripts/planner/train_planner.py \
  --headless --distributed --mixed16 --num-envs 8192 --iterations 2000 --seed 42 \
  --batch-size 4096 --microbatch-size 1024 --output outputs/planner/PPO/mixed16384
```

多卡续训保留卡数，使用 `--distributed --mixed16 --resume <包含各 rank 目录的批次路径>`。单卡 Mixed 续训加 `--mixed16 --resume "$RUN/last.pt"`，使用单独的输出目录。旧三技能权重可用于评估和回放。新双技能训练请从头启动或使用匹配的双技能权重续训。

### 续训、评估和回放

在 Isaac Lab 环境下运行 `python scripts/planner/play_planner.py` 打开[交互回放面板](docs/planner.md#planner-交互回放)。优先读取本地训练归档，找不到可用批次时读取 `models/planner/v3/`。右侧可切换地形、模型、轮次、地形等级和导航等级。也可以直接打开单地形权重。

```bash
python scripts/planner/play_planner.py --checkpoint outputs/planner/PPO/gait_climb/single/gap/last.pt
```

续训继承原地形、模型结构和课程状态，`--iterations` 为新增轮数。评估固定等级，默认使用验证集和确定性动作。每个环境分别完成 `--eval-attempts` 次，达到步数上限后剩余尝试记作未完成。

```bash
RUN=outputs/planner/PPO/gait_climb/single/gap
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
  --steps 60 --video --output outputs/planner/PPO/gait_climb/bound_probe
```

### 单服务器多卡

```bash
torchrun --standalone --nproc-per-node=4 scripts/planner/train_planner.py \
  --headless --distributed --terrain gap --num-envs 160 \
  --iterations 1000 --output outputs/planner/PPO/gait_climb/gap_ddp
```

`--num-envs` 为每卡数量。各进程写入 `rankN/`，总指标在 `rank0/`。多卡续训指定整个运行目录，单卡评估指定 `rank0/last.pt`。多卡示例需要在目标服务器另行验证。

## 3. 真机部署与 1:1 闭环 Sim2Sim

机载部署和 Sim2Sim 默认使用 **V3 双技能 Gait、Climb 与 Mixed Planner**。V4 四技能包可在新目录显式选择 `--abi v4`。版本选择与现有包的校验规则见[模型部署](hardware/inference/README.md)。

### 3.1 工作站离线预检

在具备[仿真依赖](hardware/README.md)的环境中执行以下命令。使用新的输出目录或已经核验的 V3 包。3 米为目标距离，停车后的实际位置需要单独记录。

```bash
python -B -m pytest -q tests/hardware
python scripts/hardware/run_sim2sim.py \
  --package outputs/orin-export-v3 --abi v3 --terrain flat --flat-distance 3.0 \
  --use-flat-precheck-goal --lifecycle full --envelope strict_flat --cap 1.5
```

### 3.2 机载构建与控制权交接

[机载部署手册](hardware/README.md)列出初始化、模型校验、组件绑定与只读预检步骤。新构建应使用 `infer_build` 实际输出并核验过的包名。工作站可用 `bash hardware/deploy.sh loop --version` 离线核对版本。

当前仅保留 3 米循环待命的实走入口。每次会话需现场确认，每轮须重新完成遥控交接。历史第二轮的 `motion` 退出原因仍待排查。离线仿真没有验证真实遥控交接或机载时序。
