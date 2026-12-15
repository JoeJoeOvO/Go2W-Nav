# Go2W-Nav

Go2W-Nav 是基于 Isaac Lab 的宇树 Go2W 轮足机器人 Parkour 研究项目。**当前目标是验证同一套运动先验能否支持不同地形上的独立 Planner。**

- **运动能力**由 Gait、Climb、Jump 提供。三个技能用本体感知和任务指令学习动作。共享的 16 维动作自编码器（AE）和三帧 Conditional Flow 从技能轨迹中学习动作及其时序关系。
- **地形适应**由 Planner 负责。每类地形独立训练一份 PPO 策略，在该类地形的留出场景中评估。各策略共用冻结的 AE 和 Conditional Flow，分别维护策略、价值网络、优化器和训练进度。

第一阶段分别在九类地形上评估共享先验。第二阶段计划以混合地形 PPO 为对照，用 Barrier Policy Optimization（BPO）微调共享策略，研究如何在改善一类地形表现时保留其他地形的能力。当前仓库尚未实现 BPO。

## 从哪里开始

完成[安装](#安装)后，按目标选择入口。

| 目标 | 运行步骤 |
| --- | --- |
| 用现有权重训练 Planner | 直接进入[第 5 节](#5-planner-训练)。仓库已提供配套先验，无需下载动作数据或重新训练技能。 |
| 查看三个技能的动作 | 使用[已发布模型与快速回放](#已发布模型与快速回放)中的命令。 |
| 从技能轨迹重新训练先验 | 从[第 2 节](#2-采集动作)开始，依次采集动作、训练 AE 和 Conditional Flow。自训技能时先执行[第 1 节](#1-技能训练)。 |

### Planner 如何生成动作

策略接收局部占据栅格、50 维本体状态、三维相对目标和最近三帧潜变量。每帧潜变量 z 为 16 维，三帧历史 H 共 48 维。新建的条件流 Planner 默认用这些输入共同预测逐维均值和对数标准差，初始分布为 16 维标准高斯。旧检查点继续使用原有的全局标准差。

```text
μ, log_std = Actor(OCC, proprio, goal, H)
σ      = exp(clamp(log_std, -5, 1))
x      = μ + σ * ε，ε 为独立标准高斯噪声
z      = ConditionalFlow.inverse(x, H)
action = AE.decode(z)
H      = [H[1], H[2], z]
```

默认使用无界映射 `w = x`。每个控制步输出 16 维动作，控制频率为 50 Hz。物理重置时，历史初始化为三份零动作的 AE 编码。连续换目标时保留历史。仿真使用真值位姿建图和转换目标，占据栅格以 10 Hz 更新。

## 安装

准备好可运行的 Isaac Lab、Isaac Sim 和 NVIDIA GPU 后，在对应的 Python 环境中安装项目。

```bash
git clone https://github.com/JoeJoeOvO/Go2W-Nav.git
cd Go2W-Nav
python -m pip install -e . --no-deps
python -m pip install matplotlib scikit-learn scipy numba imageio imageio-ffmpeg pillow
```

基础依赖见 `pyproject.toml`。下文命令均在仓库根目录运行。每次运行请使用新的输出目录，环境数可按显存调整。AE 与 Conditional Flow 使用单设备训练入口。CUDA 分区使用 PyTorch 配套的 Triton。

演示视频使用 Git LFS。安装 Git LFS 后运行 `git lfs install` 和 `git lfs pull` 下载完整视频。

## 已发布模型与快速回放

仓库在 [outputs/sota_model/](outputs/sota_model/) 提供五份权重。下表路径均相对于该目录。

| 模型 | 检查点 |
| --- | --- |
| Gait | `gait/model_005000.pt` |
| Climb | `climb/model_005000.pt` |
| Jump | `jump/model_006000.pt` |
| 16 维 AE（种子 44，第 500 轮） | `autoencoder/best.pt` |
| 16 维自由组合 Conditional Flow（种子 43，第 11 轮） | `conditional_flow/best.pt` |

发布批次 `20261214_prior16` 使用 Gait 5000、Jump 6000 与上一版 Climb 4500（`c0bed414`）采集的动作；当前 `climb/model_005000.pt` 已更新为 `6f42c9a` 批次权重。Conditional Flow 绑定了配套 AE 的 SHA-256，并内置初始历史。加载时会检查两者是否匹配，详见[先验交接说明](outputs/sota_model/conditional_flow/PLANNER_HANDOFF.txt)。

**当前没有预训练 Planner。** 导航评估和回放需要先在[第 5 节](#5-planner-训练)生成检查点。仓库中的三个 [Git LFS 视频](outputs/video/) 展示历史版本，不能作为当前单地形实验的评估结果。

```bash
python scripts/play_gait.py --checkpoint outputs/sota_model/gait/model_005000.pt
python scripts/play_climb.py --checkpoint outputs/sota_model/climb/model_005000.pt
python scripts/play_jump.py --checkpoint outputs/sota_model/jump/model_006000.pt
```

技能回放默认提供手动控制，添加 `--sweep --cycles 1` 可遍历指令。

### 技能权重来源

[旧批次最终权重、配置和逐轮指标](artifacts/skills/20261213_2bfd667/README.md)包含 Gait、Rough 预训练、Climb 混训和 Jump 四个阶段。训练使用提交 `2bfd667`，地形摩擦系数为 **1.0**。当前 `outputs/sota_model/` 中的 Gait 5000 轮、Climb 5000 轮（4×8192 Rough 预训练 + 8192 混训）和 Jump 6000 轮均来自提交 `6f42c9a` 的训练批次，地形摩擦系数为 **0.8**。

## 1. 技能训练

三个技能独立训练，Climb 分为 Rough 预训练和 Rough / 高台混合训练两阶段。

```bash
python scripts/train_skill.py \
  --task Go2W-Nav-Gait-v0 --num-envs 4096 --updates 5000 \
  --seed 42 --headless --output outputs/gait/run01

python scripts/train_skill.py \
  --task Go2W-Nav-Climb-Pretrain-v0 --num-envs 4096 --updates 5000 \
  --seed 42 --headless --output outputs/climb/pretrain01

python scripts/train_skill.py \
  --task Go2W-Nav-Climb-v0 \
  --pretrain-checkpoint outputs/climb/pretrain01/model_005000.pt \
  --num-envs 4096 --updates 5000 --seed 42 --headless \
  --output outputs/climb/run01

python scripts/train_skill.py \
  --task Go2W-Nav-Jump-v0 --num-envs 4096 --updates 6000 \
  --seed 42 --headless --output outputs/jump/run01
```

回放时将 `--checkpoint` 换为对应训练输出。各技能使用 Unitree 执行器。技能回放的名义接触摩擦固定为 0.64，Planner 回放与训练、评估一样，在环境启动时随机采样，名义接触摩擦范围为 [0.40, 1.00]。比较回放结果前请核对[接触摩擦配置](docs/training.md#技能与-planner-的接触摩擦)。

## 2. 采集动作

使用冻结技能采集成功轨迹，供 AE 和 Conditional Flow 共用。以下示例使用当前发布的技能模型。若使用第 1 节的自训模型，请同步更换采集和回放命令中的检查点。

```bash
for skill in gait climb jump; do
  case "$skill" in
    gait) checkpoint=outputs/sota_model/gait/model_005000.pt ;;
    climb) checkpoint=outputs/sota_model/climb/model_005000.pt ;;
    jump) checkpoint=outputs/sota_model/jump/model_006000.pt ;;
  esac
  python scripts/collect_skill_actions.py \
    --skill "$skill" --checkpoint "$checkpoint" \
    --num-envs 64 --trajectories 360 --steps 100000 --seed 42 --headless \
    --output "outputs/action_datasets/run01/$skill"
done
```

采集按完整轨迹划分训练、验证、测试集，Climb 按实际平台高度分配配额。三个技能目录中的 `manifest.json` 均应满足 `complete=true` 且 `shards` 非空。若步数耗尽仍未完成，请检查各分区的采集记录并调整采集预算。

## 3. AE 训练、评估与回放

AE 将 16 维动作映射到 16 维潜变量 z。第 3、4 节共用同一个 `DATA` 目录，两种数据来源对应不同实验。

| 数据来源 | `DATA` | 适用范围 |
| --- | --- | --- |
| 第 2 节新采集的三技能分片 | `outputs/action_datasets/run01` | 以下命令默认使用。包含独立技能轨迹，不含跨技能切换标记。 |
| 原始七组数据 | `outputs/action_datasets/20261214_prior16` | 含 Gait 内切换和四种跨技能切换。复现发布批次需要原始 `data.npz` 和 `audit.json`，两者未随仓库发布。 |

默认在单卡依次训练种子 42、43、44，用固定验证样本选择种子和轮次。单种子试跑时将 `--seeds 42 43 44` 换成 `--seed 44`。脚本将结果写入新目录，保留发布权重。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
DATA=outputs/action_datasets/run01
python scripts/train_ae.py \
  --data "$DATA" --output outputs/autoencoder/run01 \
  --latent-dim 16 --epochs 500 --patience 50 --batch-size 3072 \
  --metric-weight 0.05 --workers 42 --seeds 42 43 44 --device cuda:0

python scripts/evaluate_ae.py --mode offline --data "$DATA" \
  --ae outputs/autoencoder/run01/best.pt --curves --device cuda:0 \
  --output outputs/evaluation/run01_ae

for mode in original ae; do
  python scripts/evaluate_ae.py \
    --skill gait --mode "$mode" \
    --checkpoint outputs/sota_model/gait/model_005000.pt \
    --ae outputs/autoencoder/run01/best.pt --num-envs 64 --headless \
    --output "outputs/autoencoder/eval_gait_$mode"
done

python scripts/play_ae.py --skill gait \
  --checkpoint outputs/sota_model/gait/model_005000.pt \
  --ae outputs/autoencoder/run01/best.pt --sweep --cycles 1
```

AE 在原始 16 维动作上做最远点采样（FPS）和 Voronoi 分区，每个批次从每区均匀抽一帧。`--batch-size` 同时决定分区数。标准化只用于网络输入和输出，重构损失在原始动作上计算。局部距离项每步抽最多 192 个锚点，对照全训练集中的 4 个近邻。按区域等权验证 MSE 选模，冻结前检查所有编码均有限且严格位于 (-1, 1)。

`best.pt` 是选中权重，`training_report.json` 记录种子与轮次。各子目录保留配置、逐轮 `metrics.jsonl` 和阶段快照。`--resume` 只恢复同数据、同分区数的 AE 权重和距离比例，优化器重新初始化。离线评估输出 `test_report.json`，包含各组重构误差、腿部和轮端误差以及 latent 饱和率。`--curves` 额外生成 `training.png`。闭环对照使用采集时的同一技能权重，Climb、Jump 替换技能名与检查点即可。

## 4. 自由组合 Conditional Flow 训练与评估

在第 3 节的同一终端继续执行。若更换终端，请先将 `DATA` 设为训练该 AE 时使用的数据目录。

```bash
python scripts/train_conditional_flow.py \
  --data "$DATA" --ae outputs/autoencoder/run01/best.pt \
  --output outputs/conditional_flow/run01 --batch-size 3072 \
  --epochs 300 --patience 30 --seeds 42 43 44 --device cuda:0

python scripts/evaluate_conditional_flow.py \
  --run outputs/conditional_flow/run01 --data "$DATA" \
  --ae outputs/autoencoder/run01/best.pt --draws 1024 --device cuda:0 \
  --output outputs/evaluation/run01_conditional_flow
```

1. 校验数据、技能权重、动作接口和控制周期，冻结 AE。只保留同轨迹、同环境、同划分内的连续四帧。前三帧原始 z 按时间顺序构成历史，第四帧为目标。
2. 默认在历史空间分 3072 个一级区。各区内对目标 z 再做 FPS，覆盖半径取训练集相邻 z 的 RMS 距离 P90 乘以 `0.06 / 0.04260061`，保留三位小数。发布批次的半径为 0.057，新数据会重新计算。
3. 每步每个一级区抽一条真实三帧历史，独立等概率抽一个二级区，再从其中均匀抽目标。固定验证集在每个有样本的一级区抽 4 组、每组 32 对，按平均自由组合 NLL 选模。`paired_best.pt` 仅用来对照完整窗口的区域等权 NLL。
4. 评估时将独立测试轨迹映射到训练分区，使用另一组固定配对。报告包含自由组合、完整窗口区域等权与自然频率 NLL，分组切换、打乱或反转历史的对照，以及 100 步开环漂移。默认用标准高斯抽样，统计固定验证历史下的区域覆盖与有效区域比例，并按测试轨迹统计不同采样预算下最接近真实动作的 RMS 误差。区域命中率不能直接解释为机器人通过率。

`--draws 0` 跳过覆盖和采样预算评估。`--curves` 额外遍历各种子的阶段快照，复用相同验证历史和噪声，输出训练曲线及逐快照探索指标。此项耗时随快照数量增长。请保留完整训练目录。只有同时持有原始数据与训练记录时才能完整复评发布批次。此时将 `--data` 指向原始七组数据，`--run` 指向 `outputs/conditional_flow/20261214_prior16`，`--checkpoint` 指向 `outputs/sota_model/conditional_flow/best.pt`，`--ae` 指向 `outputs/sota_model/autoencoder/best.pt`。

当前 `best.pt` 已绑定 AE 的 SHA-256，内置三份零动作编码作为初始历史。评估输出 `interface.npz` 提供无界 w、逆变换、解码、历史滚动和重置样例。当前模型按[交接说明](outputs/sota_model/conditional_flow/PLANNER_HANDOFF.txt)直接加载。

## 5. Planner 训练

新训练用 `--terrain` 或配置中的 `terrain` 指定地形。**每次选择一类，单独初始化 PPO，并使用独立的输出目录。** 默认加载发布的 AE 和三帧 Conditional Flow，训练过程中冻结二者。

| 地形 | `--terrain` 取值 | 任务 |
| --- | --- | --- |
| 楼梯 | `pyramid_stairs`、`pyramid_stairs_inv` | 首段分别下楼、上楼 |
| 坡面 | `hf_pyramid_slope`、`hf_pyramid_slope_inv` | 首段分别下坡、上坡 |
| 起伏地面 | `boxes`、`random_rough` | 在同一地块内连续到点 |
| 沟壑 | `gap` | 每段跨到相邻格，低档取格中心，后续放宽落点 |
| 低通道 | `low_pass` | 到达通道内目标后，穿过顶板下方并从对侧出口离开 |
| 高台 | `high_platform` | 低档沿中线上台、对面下台，后续允许多角度上下台 |

### 单卡训练

以下以 Gap 为例。环境数与轮数仅作示例。

```bash
python scripts/train_planner.py --terrain gap \
  --num-envs 1024 --iterations 10000 --horizon 24 --save-interval 100 \
  --seed 42 --headless --output outputs/planner/gap01
```

每张地图有 54 个地块，地形难度 L0–L5 各 9 块。每次物理重置从当前难度抽一块。成功后从当前位置继续采样新目标。距离课程 C0–C4 单独调整目标距离，详见 [Planner 任务与课程](docs/planner.md)。

**训练输出**包括 `manifest.json`（地图与初始状态）、`metrics.jsonl`（每轮指标）、`episodes.jsonl`（目标段记录）、定期保存的 `checkpoint_*.pt` 和最新的 `last.pt`。

### 使用自训先验或运行对照

使用第 3、4 节的训练结果时，需同时指定配套 AE 和条件流。下面的配置文件只指定条件流路径，其余设置沿用单地形默认值。

```bash
printf '%s\n' '{"flow_path":"outputs/conditional_flow/run01/best.pt"}' > outputs/conditional_flow/run01/planner_config.json
python scripts/train_planner.py --terrain gap \
  --ae outputs/autoencoder/run01/best.pt \
  --config outputs/conditional_flow/run01/planner_config.json \
  --num-envs 1024 --iterations 10000 --horizon 24 --save-interval 100 \
  --seed 42 --headless --output outputs/planner/gap_custom01
```

- **直接潜变量对照**使用单独的 JSON 配置 `{"action_mapping":"direct"}`，由策略直接产生潜变量，经冻结 AE 解码。
- **混合地形对照**显式指定 `--terrain mixed`。即使跨地形目标概率为零，各环境仍分配到九类地形，共享一份 PPO 策略。
- 旧的无条件 Flow 实现已移除，依赖该实现的 Planner 检查点无法直接恢复。

### 单服务器多卡

技能和 Planner 训练中的 `--num-envs` 都表示每卡环境数。Planner 也可用 `--total-envs` 指定所有卡的总环境数，两者互斥。以下四卡 Planner 示例共同训练一份 Gap 策略。

```bash
# 四卡技能训练，总计 4096 个环境
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc-per-node=4 \
  scripts/train_skill.py --distributed --task Go2W-Nav-Gait-v0 \
  --num-envs 1024 --updates 5000 --headless --output outputs/gait/multigpu01

# 四卡 Conditional Flow Planner，总计 8192 个环境
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc-per-node=4 \
  scripts/train_planner.py --distributed --terrain gap \
  --total-envs 8192 --iterations 10000 --horizon 24 --save-interval 100 \
  --seed 42 --headless --output outputs/planner/gap_multigpu01
```

### 回放、录制与评估

以下两个入口在同一验证场景使用均值动作。评测与回放继承检查点中的地形及先验。比较采样动作时分别指定 `--eval-mode sample`、`--mode sample`，保持种子、难度、划分和环境数相同。

```bash
python scripts/evaluate_planner.py --resume outputs/planner/gap01/last.pt \
  --eval-level 2 --eval-course 3 --eval-split validation --eval-seed 1042 --eval-mode mean \
  --num-envs 1 --eval-attempts 4 --eval-steps 6000 --headless \
  --output outputs/planner/gap01_eval

python scripts/play_planner.py --checkpoint outputs/planner/gap01/last.pt \
  --level 2 --course 3 --split validation --seed 1042 --mode mean \
  --output outputs/planner/gap01_play
```

### 如何读评估结果

先检查 `evaluation_summary.json` 中的 `complete` 和 `missing_attempts`。示例要求每个环境完成 4 个目标段，控制步上限为 6000。若 `complete=false`，请增加步数预算并换用新输出目录重跑。逐段记录在 `evaluation.json`。

| `per_terrain` 中的字段 | 含义 |
| --- | --- |
| `episodes` | 已结束的目标段数，一个物理回合可以包含多个目标段 |
| `arrivals` | 稳定到达目标位置的段数 |
| `successes`、`success_rate` | 同时满足该地形支撑和任务判据的成功段数及其占比 |
| `passages` | 实际跨沟落地、完成上下台或穿过通道的次数 |

例如从通道原入口退出可以完成外部目标，但不会计为穿通。评估上下台或穿通道时，需结合至少两个连续成功段复核。选模使用 `validation`，最终测试使用 `--eval-split test` 和独立的 `--eval-seed`。回放可添加 `--video --steps 3000`。

### 续训

单卡从 `last.pt` 恢复策略、优化器和课程。以下命令在原有轮次上追加 1000 轮，仿真轨迹从新的尝试开始。

```bash
python scripts/train_planner.py --resume outputs/planner/gap01/last.pt \
  --iterations 1000 --headless --output outputs/planner/gap01_resume
```

续训和评估继承检查点中的任务与先验，不传 `--terrain` 或 `--config`。多卡续训使用原卡数，`--resume` 指向包含各 `rank*` 子目录的运行根目录。单卡评测多卡模型可直接选用 `rank0/last.pt`。

## 项目结构

```text
Go2W-Nav/
├── scripts/                       训练、采集、回放和评估入口
├── src/go2w_nav/
│   ├── terrain_free_loco/         三技能、数据采集、AE 与 Conditional Flow
│   ├── multi_terrain_nav/         单地形任务、地块布局、Planner PPO、评估与回放
│   └── common/                    机器人资产、执行器与公共组件
├── artifacts/skills/              历史技能训练批次
├── outputs/
│   ├── sota_model/                发布模型及来源记录
│   └── video/                     演示视频（Git LFS）
├── tests/                         核心逻辑测试
├── docs/                          详细说明
└── third_party/                   第三方来源与许可证
```

训练过程、数据集和评估结果按任务保存在 `outputs/`，不随仓库发布。更多信息见 [技能训练](docs/training.md)、[历史 AE 实验](docs/action_autoencoder.md)、[Planner](docs/planner.md) 和 [第三方许可](third_party/README.md)。
