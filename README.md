# Go2W-Nav

基于 Isaac Lab 的 Unitree Go2W 轮足机器人学习框架。

- **Terrain-Free Loco**：独立训练 Gait、Climb、Jump，采集动作并训练共享动作 AE 和自由组合 Conditional Flow。
- **Multi-Terrain Nav**：使用占据栅格、本体状态与三维目标训练导航 Planner，通过冻结的动作先验生成机器人动作。

当前使用 PPO，技能和 Planner 支持单卡与单服务器多卡训练。BPO 尚未实现。

## 复现流程

```text
技能训练与回放 → 动作采集 → AE 训练与评估
                              ├─→ 直接 latent Planner
                              └─→ Conditional Flow → Conditional Flow Planner
                                                      ↓
                                               导航回放与评估
```

Conditional Flow 以之前三帧 latent 为条件；Planner 同时接收这段历史。AE Decoder 和 Conditional Flow 在导航训练中保持冻结。

## 安装

先准备可运行的 Isaac Lab / Isaac Sim 环境与 NVIDIA GPU，然后在该 Python 环境中执行：

```bash
git clone https://github.com/JoeJoeOvO/Go2W-Nav.git
cd Go2W-Nav
python -m pip install -e . --no-deps
python -m pip install matplotlib scikit-learn scipy numba imageio imageio-ffmpeg pillow
```

基础依赖见 `pyproject.toml`。下文命令均在仓库根目录运行；输出目录应使用新的运行名，环境数可按显存调整。AE 与 Conditional Flow 使用单设备训练入口。CUDA 分区使用 PyTorch 配套的 Triton。

演示视频使用 Git LFS。安装 Git LFS 后运行 `git lfs install` 和 `git lfs pull` 下载完整视频。

## 已发布模型与快速回放

模型位于 `outputs/sota_model/`：

| 模型 | 检查点 |
| --- | --- |
| Gait | `gait/model_005000.pt` |
| Climb | `climb/model_004500.pt` |
| Jump | `jump/model_006000.pt` |
| 16 维 AE（种子 44，第 500 轮） | `autoencoder/best.pt` |
| 16 维自由组合 Conditional Flow（种子 43，第 11 轮） | `conditional_flow/best.pt` |

本地 16 维 AE 和自由组合 Conditional Flow 使用当前三个专家采集的数据，需成对加载。本地动作数据、AE、条件流与评估记录分别保存在 `outputs/action_datasets/`、`outputs/autoencoder/`、`outputs/conditional_flow/` 和 `outputs/evaluation/` 下的 `20261214_prior16/` 目录。

`outputs/sota_model/planner/` 预留给后续选出的 Planner。当前未提供预训练 Planner 权重，回放请使用训练产生的检查点。

```bash
python scripts/play_gait.py --checkpoint outputs/sota_model/gait/model_005000.pt
python scripts/play_climb.py --checkpoint outputs/sota_model/climb/model_004500.pt
python scripts/play_jump.py --checkpoint outputs/sota_model/jump/model_006000.pt
```

技能回放默认提供手动控制，添加 `--sweep --cycles 1` 可遍历指令。三个历史导航演示视频位于 `outputs/video/`。

## 2026-12-13 技能训练结果

[旧批次最终权重、配置和逐轮指标](artifacts/skills/20261213_2bfd667/README.md)包含 Gait、Rough 预训练、Climb 混训和 Jump 四个阶段。训练使用提交 `2bfd667`，地形摩擦系数为 **1.0**。当前 `outputs/sota_model/` 中的 Gait 5000 轮和 Jump 6000 轮来自提交 `6f42c9a` 的训练批次，地形摩擦系数为 **0.8**。Climb 保留原有的 4500 轮权重。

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

使用冻结技能采集成功轨迹，供 AE 和 Conditional Flow 共用。以下示例使用当前发布的技能模型：

```bash
for skill in gait climb jump; do
  case "$skill" in
    gait) checkpoint=outputs/sota_model/gait/model_005000.pt ;;
    climb) checkpoint=outputs/sota_model/climb/model_004500.pt ;;
    jump) checkpoint=outputs/sota_model/jump/model_006000.pt ;;
  esac
  python scripts/collect_skill_actions.py \
    --skill "$skill" --checkpoint "$checkpoint" \
    --num-envs 64 --trajectories 360 --steps 100000 --seed 42 --headless \
    --output "outputs/action_datasets/run01/$skill"
done
```

以上是三技能独立轨迹采集示例，按轨迹划分训练、验证、测试集。采集达到配额后才会标记完成；若步数耗尽仍未完成，应检查采集报告后调整策略或采集预算。

## 3. AE 训练、评估与回放

新训练采用 **16 维 latent**。AE 将 16 维动作编码为 16 维 z，Conditional Flow 使用前三帧原始 z（共 48 维）生成下一帧。各地形的独立 Planner 共用同一套冻结权重、标准化参数和初始历史。
正式入口支持两种输入。要复现实验，使用现有七组数据 `outputs/action_datasets/20261214_prior16` 下的 `data.npz` 和 `audit.json`，其中包含 Gait 内切换和四种跨技能切换。要使用第 2 节新采集的三技能数据，将下方 `DATA` 改为 `outputs/action_datasets/run01`。三技能分片不含跨技能切换标记。

两个阶段都在原始训练集上拟合分区。默认在单卡依次训练种子 42、43、44，使用同一组固定的验证样本选择种子和轮次。单种子试跑可用 `--seed 44`。每次使用新的输出目录，脚本不会自动替换发布权重。建议用以下设置复现记录中的 CPU 数值归约方式。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
DATA=outputs/action_datasets/20261214_prior16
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
2. 在历史空间分 3072 个一级区。各区内对目标 z 再做 FPS，覆盖半径取训练集相邻 z 的 RMS 距离 P90 乘以 `0.06 / 0.04260061`，保留三位小数。当前数据与选中 AE 得到 0.057。
3. 每步每个一级区抽一条真实三帧历史，独立等概率抽一个二级区，再从其中均匀抽目标。固定验证集每个有样本的一级区抽 4 组、每组 32 对，按平均自由组合 NLL 选模。`paired_best.pt` 仅用来对照完整窗口的区域等权 NLL。
4. 评估时将独立测试轨迹映射到训练分区，使用另一组固定配对。报告包含自由组合、完整窗口区域等权与自然频率 NLL，分组切换、打乱或反转历史的对照，以及 100 步开环漂移。默认用标准高斯抽样，统计固定验证历史下的区域覆盖与有效区域比例，并按测试轨迹统计不同采样预算下最接近真实动作的 RMS 误差。区域命中率不能直接解释为机器人通过率。

`--draws 0` 跳过覆盖和采样预算评估。`--curves` 额外遍历各种子的阶段快照，复用相同验证历史和噪声，输出训练曲线及逐快照探索指标。此项耗时随快照数量增长。请保留完整训练目录。复评发布模型时，`--run` 指向 `outputs/conditional_flow/20261214_prior16`，`--checkpoint` 指向 `outputs/sota_model/conditional_flow/best.pt`，`--ae` 指向 `outputs/sota_model/autoencoder/best.pt`。

当前 `best.pt` 已绑定 AE 的 SHA-256，内置三份零动作编码作为初始历史。评估输出 `interface.npz` 提供无界 w、逆变换、解码、历史滚动和重置样例。当前模型按[交接说明](outputs/sota_model/conditional_flow/PLANNER_HANDOFF.txt)直接加载。下节旧示例中从 `gait_windows.npz` 写入初始历史的步骤不适用于本流程。

## 5. Planner 训练

导航环境包含九类地形，支持连续三维目标和跨地形采样。以下以 Conditional Flow Planner 为例。

先为条件先验设置一段来自训练数据的初始三帧历史，用于环境初始化和重置：

```bash
python - <<'PY'
from pathlib import Path
import numpy as np
import torch
run = Path('outputs/conditional_flow/run01')
state = torch.load(run / 'best.pt', map_location='cpu', weights_only=False)
with np.load(run / 'gait_windows.npz') as data:
    history = data['windows'][np.flatnonzero(data['split'] == 0)[0], :3].copy()
state['planner_initial_history'] = torch.from_numpy(history)
torch.save(state, run / 'planner_flow.pt')
PY

mkdir -p outputs/planner
cat > outputs/planner/conditional_config.json <<'JSON'
{
  "action_mapping": "flow",
  "conditional_flow": true,
  "flow_path": "outputs/conditional_flow/run01/planner_flow.pt",
  "flow_bound": 3.0
}
JSON

python scripts/train_planner.py \
  --ae outputs/autoencoder/run01/best.pt \
  --config outputs/planner/conditional_config.json \
  --num-envs 1024 --iterations 10000 --horizon 24 --save-interval 100 \
  --seed 42 --headless --output outputs/planner/conditional01
```

对照训练：直接 latent Planner 不传 `--config`；无条件 Flow Planner 将 `conditional_flow` 设为 `false`，并将 `flow_path` 指向无条件 Flow 的 `best.pt`。

### 单服务器多卡

技能训练的 `--num-envs` 表示每卡环境数，Planner 的 `--total-envs` 表示所有卡的总环境数。

```bash
# 四卡技能训练，总计 4096 个环境
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc-per-node=4 \
  scripts/train_skill.py --distributed --task Go2W-Nav-Gait-v0 \
  --num-envs 1024 --updates 5000 --headless --output outputs/gait/multigpu01

# 四卡 Conditional Flow Planner，总计 8192 个环境
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc-per-node=4 \
  scripts/train_planner.py --distributed \
  --ae outputs/autoencoder/run01/best.pt \
  --config outputs/planner/conditional_config.json \
  --total-envs 8192 --iterations 10000 --horizon 24 --save-interval 100 \
  --seed 42 --headless --output outputs/planner/conditional_multigpu01
```

### 回放、录制与评估

```bash
python scripts/play_planner.py \
  --checkpoint outputs/planner/conditional01/last.pt \
  --all-terrains-route --output outputs/planner/play01

python scripts/evaluate_planner.py \
  --resume outputs/planner/conditional01/last.pt \
  --eval-level 0 --eval-seed 1042 --eval-steps 1500 --headless \
  --output outputs/planner/eval01
```

回放添加 `--video --steps 3000` 可录制视频。多卡训练使用 `rank0/last.pt` 等对应检查点。恢复 Planner 训练使用 `--resume`，恢复技能训练使用 `--checkpoint`。

## 项目结构

```text
Go2W-Nav/
├── scripts/                       训练、采集、回放和评估入口
├── src/go2w_nav/
│   ├── terrain_free_loco/         三技能、数据采集、AE 与 Conditional Flow
│   ├── multi_terrain_nav/         导航环境、Planner、PPO 与回放
│   └── common/                    机器人资产、执行器与公共组件
├── outputs/
│   ├── sota_model/                发布模型及来源记录
│   └── video/                     演示视频（Git LFS）
├── tests/                         核心逻辑测试
├── docs/                          详细说明
└── third_party/                   第三方来源与许可证
```

训练过程、数据集和评估结果按任务保存在 `outputs/`，不随仓库发布。更多信息见 [技能训练](docs/training.md)、[AE](docs/action_autoencoder.md)、[Planner](docs/planner.md) 和 [第三方许可](third_party/README.md)。
