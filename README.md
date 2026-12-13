# Go2W-Nav

基于 Isaac Lab 的 Unitree Go2W 轮足机器人学习框架。

- **Terrain-Free Loco**：独立训练 Gait、Climb、Jump，采集动作并训练共享动作 AE、Normalizing Flow 和 Conditional Flow。
- **Multi-Terrain Nav**：使用占据栅格、本体状态与三维目标训练导航 Planner，通过冻结的动作先验生成机器人动作。

当前使用 PPO，技能和 Planner 支持单卡与单服务器多卡训练。BPO 尚未实现。

## 复现流程

```text
技能训练与回放 → 动作采集 → AE 训练与评估
                              ├─→ 直接 latent Planner
                              ├─→ Flow → Flow Planner
                              └─→ Conditional Flow → Conditional Flow Planner
                                                      ↓
                                               导航回放与评估
```

Conditional Flow 以之前三帧 latent 为条件；Planner 同时接收这段历史。AE Decoder 和 Flow 在导航训练中保持冻结。

## 安装

先准备可运行的 Isaac Lab / Isaac Sim 环境与 NVIDIA GPU，然后在该 Python 环境中执行：

```bash
git clone https://github.com/JoeJoeOvO/Go2W-Nav.git
cd Go2W-Nav
python -m pip install -e . --no-deps
python -m pip install matplotlib scikit-learn scipy imageio imageio-ffmpeg pillow
```

基础依赖见 `pyproject.toml`。下文命令均在仓库根目录运行；输出目录应使用新的运行名，环境数可按显存调整。AE 与 Flow 使用单设备训练入口。

演示视频使用 Git LFS。安装 Git LFS 后运行 `git lfs install` 和 `git lfs pull` 下载完整视频。

## 已发布模型与快速回放

模型位于 `outputs/sota_model/`：

| 模型 | 检查点 |
| --- | --- |
| Gait | `gait/model_005000.pt` |
| Climb | `climb/model_004500.pt` |
| Jump | `jump/model_006000.pt` |
| 12 维 AE | `autoencoder/best.pt` |
| Flow | `flow/best.pt` |
| Conditional Flow | `conditional_flow/best.pt` |
| Flow Planner | `planner/model_006000.pt` |
| Conditional Flow Planner | `conditional flow planner/model_007600.pt` |

来源与模型对应关系见各目录的 `provenance.json`。发布的 AE 来自此前的技能检查点，与当前 Climb、Jump 权重不同；从当前技能重新采集时，应重新训练配套 AE 和 Flow。Planner 检查点已内置其配套 AE 与 Flow，可直接回放。

```bash
python scripts/play_gait.py --checkpoint outputs/sota_model/gait/model_005000.pt
python scripts/play_climb.py --checkpoint outputs/sota_model/climb/model_004500.pt
python scripts/play_jump.py --checkpoint outputs/sota_model/jump/model_006000.pt

python scripts/play_planner.py \
  --checkpoint "outputs/sota_model/conditional flow planner/model_007600.pt" \
  --all-terrains-route --output outputs/planner/play_pretrained
```

技能回放默认提供手动控制，添加 `--sweep --cycles 1` 可遍历指令。三个导航演示视频位于 `outputs/video/`。

## 2026-12-13 技能训练结果

[本批最终权重、配置和逐轮指标](artifacts/skills/20261213_2bfd667/README.md)包含 Gait、Rough 预训练、Climb 混训和 Jump 四个阶段。训练使用提交 `2bfd667`，地形摩擦系数为 **1.0**。当前代码的默认值已改为 **0.8**。上方 `outputs/sota_model/` 的发布基线保持不变。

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

使用冻结技能采集成功轨迹，供 AE 和 Flow 共用。以下示例使用当前发布的技能模型：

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

数据保留连续控制步与轨迹级训练、验证、测试划分。采集达到配额后才会标记完成；若步数耗尽仍未完成，应检查采集报告后调整策略或采集预算。

## 3. AE 训练、评估与回放

```bash
python scripts/train_ae.py \
  --data outputs/action_datasets/run01 --output outputs/autoencoder/run01 \
  --latent-dim 12 --epochs 2000 --batch-size 3072 \
  --metric-weight 0.05 --seed 42 --device cuda:0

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

Climb、Jump 使用相同入口，替换技能名与检查点。评估必须使用采集数据时的同一技能权重。AE 保存验证集最优模型 `best.pt`，支持通过 `--resume` 加载已有检查点继续训练。

## 4. Flow 训练与评估

无条件 Flow：

```bash
python scripts/train_flow.py \
  --data outputs/action_datasets/run01 --ae outputs/autoencoder/run01/best.pt \
  --output outputs/latent_flow/run01 --epochs 300 --device cuda:0

python scripts/evaluate_flow.py \
  --run outputs/latent_flow/run01 --ae outputs/autoencoder/run01/best.pt \
  --output outputs/latent_flow/eval01
```

Conditional Flow：

```bash
python scripts/train_conditional_flow.py \
  --data outputs/action_datasets/run01 --ae outputs/autoencoder/run01/best.pt \
  --output outputs/conditional_flow/run01 --epochs 300 --device cuda:0

python scripts/evaluate_conditional_flow.py \
  --run outputs/conditional_flow/run01 \
  --unconditional outputs/latent_flow/run01/best.pt --device cuda:0
```

两个 Flow 必须使用同一个 AE。评估需要训练目录中的 latent / 连续窗口数据，请保留完整训练输出。这里的评估为离线分布和生成诊断，机器人表现通过 Planner 回放与评估验证。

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
│   ├── terrain_free_loco/         三技能、数据采集、AE 与 Flow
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
