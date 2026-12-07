# Go2W-Nav

本项目使用 Isaac Lab 训练 Go2W 的三个独立技能：**gait**（含姿态控制）、**climb**（Rough 预训练后学习高台）和 **jump**（GoalGrid 跳跃），并将三技能动作用于共享动作 Autoencoder（AE）训练。

复现顺序：**环境准备 → 独立技能训练 → 冻结技能并采集动作 → AE 训练 → 原策略/AE 回放对照**。已新增 **occ + 50 维本体 + 3 维目标 → 16 维 latent → 冻结 Decoder** 的九地形 Planner PPO，全部采用当前 Unitree 执行器。入口、奖励、参数和验收限制见 [Planner 说明](docs/planner.md)。本地新训练默认启用连续三维目标与运动正则（任务版本 2），旧 checkpoint 保持原任务模式。BPO 尚未实现。

## 1. 准备环境

先安装并配置兼容的 Isaac Sim / Isaac Lab。项目曾使用 Python 3.10、Isaac Sim 4.5、PyTorch 2.7.0+cu128 和本机 Isaac Lab 安装运行；这不是完整锁定的依赖环境。安装本项目不会自动安装 Isaac Sim / Isaac Lab。

```bash
git clone https://github.com/JoeJoeOvO/Go2W-Nav.git
cd Go2W-Nav
conda activate env_isaaclab
python -m pip install -e . --no-deps
```

`env_isaaclab` 是示例环境名，替换为自己的 Isaac Lab 环境。`--no-deps` 保留已有 PyTorch/CUDA 环境；缺失的项目依赖按 `pyproject.toml` 补齐。以下所有命令均在项目根目录执行。

每次训练、采集使用新的输出目录，避免覆盖旧结果。所有示例中的运行名都可自行替换。

## 2. 训练三个技能

三个技能独立训练，各自使用网络、优化器和配置。单卡命令中的 `--num-envs 4096` 是示例规模；显存不足时可降低，但会改变每次更新的采样量。

### 2.1 Gait

```bash
python scripts/train_skill.py \
  --task Go2W-Nav-Gait-v0 \
  --num-envs 4096 --updates 5000 --seed 42 \
  --device cuda:0 --headless \
  --output outputs/gait/run01
```

训练速度、步态、机身高度和 roll/pitch 控制。当前 roll/pitch 指令范围为 ±20°。

最终模型：`outputs/gait/run01/model_005000.pt`。

### 2.2 Climb：先预训练，再训练高台

第一阶段：Rough 预训练。

```bash
python scripts/train_skill.py \
  --task Go2W-Nav-Climb-Pretrain-v0 \
  --num-envs 4096 --updates 5000 --seed 42 \
  --device cuda:0 --headless \
  --output outputs/climb/pretrain01
```

第一阶段完成后，再启动高台训练：

```bash
python scripts/train_skill.py \
  --task Go2W-Nav-Climb-v0 \
  --pretrain-checkpoint outputs/climb/pretrain01/model_005000.pt \
  --num-envs 4096 --updates 5000 --seed 42 \
  --device cuda:0 --headless \
  --output outputs/climb/run01
```

高台阶段加载预训练网络和优化器状态，阶段内迭代编号重新计数。最终模型为 `outputs/climb/run01/model_005000.pt`。不要跳过前置训练直接启动高台任务。

### 2.3 Jump

```bash
python scripts/train_skill.py \
  --task Go2W-Nav-Jump-v0 \
  --num-envs 4096 --updates 6000 --seed 42 \
  --device cuda:0 --headless \
  --output outputs/jump/run01
```

最终模型：`outputs/jump/run01/model_006000.pt`。GoalGrid 所需参考轨迹已包含在源码资源中，它们不是已训练策略权重。

当前三技能开启自碰撞，统一使用真机 `UnitreeActuatorCfg`（含 `X1/X2/Y1/Y2` 速度-力矩外特性、`armature=0.01`、库仑/粘性摩擦 `Fs/Fd`；髋/大腿与轮毂 `23.5 Nm / 30 rad/s`，小腿按 1.5× 连杆为 `35.0 Nm / 20 rad/s`、`Y1=31.5/Y2=35.0`；训练和回放均启用 `min_delay=1, max_delay=4` 与 `align_actuators_delay`），地形基础摩擦 `1.0` 配合三技能统一的接触静/动摩擦随机化 `[0.50, 1.25]`（Play 回放关闭摩擦随机化）。各技能奖励、观测和求解器迭代次数仍分别配置。当前本地 `outputs/sota_model/` 为 35 Nm + 接触摩擦随机化 `[0.50, 1.25]` 的三技能训练结果；AE 必须匹配其采集所用的技能 checkpoint。

### 2.4 单服务器多卡

以四张 GPU、每卡 1024 个环境为例，总计 4096 个环境：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun \
  --standalone --nnodes=1 --nproc-per-node=4 \
  scripts/train_skill.py --distributed \
  --task Go2W-Nav-Gait-v0 \
  --num-envs 1024 --updates 5000 --seed 42 --headless \
  --output outputs/gait/server01
```

其他技能替换 `--task` 和输出目录；climb 高台阶段仍需 `--pretrain-checkpoint`。`--num-envs` 表示**每卡**环境数，训练器同步参数与梯度，仅主进程保存结果。当前范围为单服务器多卡；具体服务器的 Isaac Sim 渲染设备映射仍需按安装环境配置。

### 2.5 恢复训练与查看曲线

```bash
python scripts/train_skill.py \
  --task Go2W-Nav-Gait-v0 \
  --checkpoint outputs/gait/run01/model_005000.pt \
  --num-envs 4096 --updates 1000 \
  --device cuda:0 --headless \
  --output outputs/gait/resume01

tensorboard --logdir outputs/gait
```

`--updates` 是本次额外更新次数。恢复时重建环境，不保证与未中断训练逐步一致。训练目录保存 checkpoint、`env.yaml`、`agent.yaml`、`run.json`、`metrics.jsonl` 和 TensorBoard 记录。

## 3. 回放技能

三个独立脚本默认有界面、单环境、实时运行。Gait 默认显示手动指令面板；Climb 和 Jump 默认遍历预设案例。

```bash
python scripts/play_gait.py \
  --checkpoint outputs/gait/run01/model_005000.pt \
  --device cuda:0

python scripts/play_climb.py \
  --checkpoint outputs/climb/run01/model_005000.pt \
  --device cuda:0 --cycles 1

python scripts/play_jump.py \
  --checkpoint outputs/jump/run01/model_006000.pt \
  --device cuda:0 --cycles 1
```

| 入口 | 默认遍历内容 | 可选参数 |
| --- | --- | --- |
| `play_gait.py` | 右侧面板手动选择 gait、输入运动与姿态参数，点击 Confirm 发送 | `--sweep` 切换为自动遍历；`--seconds 6` 调整遍历时长 |
| `play_climb.py` | 0.5～1.0 m/s 六档前进速度，保持世界航向 0 | `--seconds 30` |
| `play_jump.py` | 距离 × 横向位置 × 高度，共 27 组，速度为 1 m/s | `--steps` 限制总步数 |

Gait 加 `--sweep --cycles 1` 可按当前训练 CMD 范围自动遍历。无界面运行会自动采用遍历模式，应指定有限 `--cycles`；Jump 也可使用 `--steps`。可视化资源紧张时可尝试 `--small-scene-buffers`，此选项仅用于少量机器人回放。

历史通用回放脚本保留在本地 `scripts/archive/play.py`，主线使用上面的三个独立技能回放入口。

仓库也提供 `outputs/sota_model/{gait,climb,jump}/model_005000.pt`，替换以上 checkpoint 路径即可查看选定模型，无需先重新训练。

## 4. 准备 AE 动作数据

AE 训练不直接读取技能 checkpoint，而是读取三个技能产生的动作数据。动作必须是策略输出的 **16 维原始动作**，在执行器缩放之前记录；三技能的关节顺序、动作缩放和偏移必须一致。

公开仓库包含 `scripts/collect_skill_actions.py` 及采集实现，但不包含动作数据集。可用以下命令逐技能采集（将 gait 替换为 climb、jump，分别指定模型和输出目录）：

```bash
python scripts/collect_skill_actions.py --skill gait \
  --checkpoint outputs/sota_model/gait/model_005000.pt \
  --output outputs/action_datasets/run01/formal/gait \
  --num-envs 64 --steps 4000 --seed 20261202 --headless --device cuda:0
```

也可在已经安装本项目的 Isaac Lab 环境中顺序采集三技能：

```bash
python - <<'PY'
from pathlib import Path
from types import SimpleNamespace
from isaaclab.app import AppLauncher

launcher = AppLauncher(headless=True, device="cuda:0")
try:
    from go2w_nav.terrain_free_loco.datasets.collection import collect
    checkpoints = {
        "gait": "outputs/gait/run01/model_005000.pt",
        "climb": "outputs/climb/run01/model_005000.pt",
        "jump": "outputs/jump/run01/model_006000.pt",
    }
    for skill, checkpoint in checkpoints.items():
        collect(SimpleNamespace(
            skill=skill,
            checkpoint=Path(checkpoint),
            output=Path("outputs/action_datasets/run01/formal") / skill,
            num_envs=64,
            steps=4000,
            shard_steps=250,
            seed=20261202,
            device="cuda:0",
        ))
finally:
    launcher.app.close()
PY
```

也可以将 `checkpoints` 改为 `outputs/sota_model/` 中的三技能模型。采集使用冻结策略的确定性输出，不更新技能权重；关闭观测噪声，保留任务的物理随机化和指令分布。Jump 包含参考状态初始化，不是纯地面起跳成功数据。

数据目录结构：

```text
outputs/action_datasets/run01/formal/
├── gait/
│   ├── manifest.json
│   ├── actions_0000.npz
│   ├── ...
│   ├── env.yaml
│   └── episodes.json
├── climb/                   同上
└── jump/                    同上
```

训练读取各 NPZ 中的 `actions`（N×16）、`split`（0/1/2 对应训练/验证/测试）和 `phase`。`manifest.json` 包含完整性标志、分片文件及 SHA-256、技能 checkpoint SHA-256 和动作接口。采集器自动生成这些字段，并按环境流划分数据，避免同一 episode 跨集合。

## 5. 训练共享动作 Autoencoder

```bash
python scripts/train_ae.py \
  --data outputs/action_datasets/run01/formal \
  --output outputs/autoencoder/run01/seed42 \
  --epochs 100 --batch-size 3072 \
  --metric-weight 0.05 --seed 42 --device cuda:0
```

当前 AE 为 `16 → 128 → 64 → 16 → 64 → 128 → 16`，latent 使用 tanh。Decoder 只接收 latent，不接收本体状态、指令或技能 ID。输入和重建输出均使用原始策略动作单位，标准化由模型内部完成。

| 参数 | 作用 |
| --- | --- |
| `--data` | 包含 gait/climb/jump 子目录的数据根目录 |
| `--output` | 新建的训练输出目录，不可已存在 |
| `--epochs` | 训练轮数，默认 100 |
| `--batch-size` | 默认 3072，必须能被 3 整除，每技能各占三分之一 |
| `--metric-weight` | 局部距离保持损失权重，默认 0.05 |
| `--seed` | 训练随机种子 |
| `--device` | 单次 AE 训练使用的设备 |

该入口是单设备训练，不支持 `torchrun`、DDP 或 checkpoint 续训。多个 seed 可以独立运行，不代表梯度同步的多卡训练。训练数据会载入指定设备，数据集增大时需要考虑显存容量。

复现三个 seed 可顺序运行：

```bash
for seed in 42 43 44; do
  python scripts/train_ae.py \
    --data outputs/action_datasets/run01/formal \
    --output outputs/autoencoder/three_seeds/seed${seed} \
    --epochs 100 --batch-size 3072 --metric-weight 0.05 \
    --seed "${seed}" --device cuda:0
done
```

每个训练目录包含：

```text
seed42/
├── best.pt            按三技能均衡验证 MSE 选出的模型
├── config.json        网络、数据来源及超参数
├── metrics.jsonl      每个 epoch 的训练和验证记录
└── test_report.json   最佳验证模型的测试集结果
```

多个 seed 之间同样按验证 MSE 选模型，不用测试集或闭环结果选择。16 维 latent 与动作维数相同，属于动作空间重参数化，不是维数压缩。

## 6. 用 AE 重建动作进行回放

将技能输出通过 `action → Encoder → latent → Decoder → action` 后执行。以自己训练的 gait 和 AE 为例：

```bash
python scripts/play_gait.py \
  --checkpoint outputs/gait/run01/model_005000.pt \
  --ae outputs/autoencoder/run01/seed42/best.pt \
  --cycles 1 --device cuda:0 \
  --record-latents outputs/latent_visualization/run01/gait.npz
```

climb、jump 分别替换脚本和技能 checkpoint。去掉 `--ae` 与 `--record-latents` 即可回放原策略。

直接使用仓库发布的选定模型：

```bash
python scripts/play_gait.py \
  --checkpoint outputs/sota_model/gait/model_005000.pt \
  --ae outputs/sota_model/autoencoder/best.pt \
  --cycles 1 --device cuda:0
```

回放会核对 AE 训练数据记录的技能 checkpoint 哈希。重新训练的技能不能随意搭配旧 AE；应使用采集该 AE 数据时的同一技能模型，或重新采集并训练 AE。

`--record-latents` 保存动作、重建动作、latent、指令等 NPZ 数据及 JSON 元信息，目标文件不能已存在。重建误差低并不自动证明闭环技能保持；回放也不替代正式闭环统计评估。

## 7. 项目结构与发布范围

```text
src/go2w_nav/
├── terrain_free_loco/
│   ├── skills/{gait,climb,jump}/  三技能环境与配置
│   ├── tasks.py                  任务注册
│   ├── datasets/                 动作采集实现
│   ├── autoencoder/              AE 模型与损失
│   ├── latent_flow/              冻结 AE 的 normalizing flow 先验
│   ├── evaluation/               PCA 和 latent 记录组件
│   ├── shared_decoder/           预留
│   └── configs/                  预留
├── common/                       机器人资产、公共任务组件、PPO
└── multi_terrain_nav/            Planner PPO、占据栅格观测、九地形与分布式训练；BPO 预留
scripts/                         训练、回放及 AE 训练数据采集入口
tests/                           训练核心、轨迹、PCA 和 AE 测试
docs/                            方法、来源与验证说明
third_party/                     第三方来源和许可证
outputs/sota_model/               选定模型（当前本地为三个技能）
```

主线脚本统一为：

```text
scripts/
├── train_skill.py            三技能训练（含 Climb 预训练）
├── play_gait.py              Gait 指令遍历回放
├── play_climb.py             Climb 指令遍历回放
├── play_jump.py              Jump 指令遍历回放
├── collect_skill_actions.py  技能原始 action 采集
├── train_ae.py               共享动作 AE 训练
├── evaluate_ae.py            原策略与 AE 的闭环评估
├── play_ae.py                选择技能进行 AE 闭环回放
├── train_flow.py             冻结 AE 后训练 latent flow
├── evaluate_flow.py          Flow 留出集和生成分布评估
├── train_planner.py          九地形 Planner PPO 训练
├── play_planner.py           Planner 可视化回放
├── evaluate_planner.py       Planner 确定性评估，不更新策略
├── analysis/                辅助分析、绘图，仅本地
├── trajectory_generation/   Jump 轨迹生成工具，仅本地
└── archive/                 历史通用回放与实验材料，仅本地
```

上述 13 个主线入口纳入版本管理。AE/Flow/Planner 核心代码位于 `src/go2w_nav/`；BPO 尚未实现。Jump 必需的参考轨迹仍在源码包内，不移动到历史目录。

统一入口示例（输出目录必须使用新的运行名）：

```bash
# AE 闭环回放：附加参数传给对应的 play_<skill>.py
python scripts/play_ae.py --skill gait --checkpoint outputs/sota_model/gait/model_005000.pt --ae outputs/autoencoder/run01/best.pt --cycles 1 --device cuda:0

# AE 对照评估：分别运行 original 和 ae，使用不同输出目录
python scripts/evaluate_ae.py --skill gait --mode ae --checkpoint outputs/sota_model/gait/model_005000.pt --ae outputs/autoencoder/run01/best.pt --output outputs/autoencoder/eval_gait01 --headless

# Flow：依赖完整动作数据和匹配 AE；评估还读取训练目录中的 latent 数据
python scripts/train_flow.py --data outputs/action_datasets/run01 --ae outputs/autoencoder/run01/best.pt --output outputs/flow/run01 --epochs 60 --device cuda:0
python scripts/evaluate_flow.py --run outputs/flow/run01 --ae outputs/autoencoder/run01/best.pt --output outputs/flow/eval01

# Planner：AE/Flow 映射等参数通过 PlannerConfig JSON 配置，见 docs/planner.md
python scripts/train_planner.py --ae outputs/autoencoder/run01/best.pt --num-envs 4096 --iterations 2000 --output outputs/planner/run01 --headless
python scripts/evaluate_planner.py --resume outputs/planner/run01/last.pt --eval-level 0 --eval-steps 1500 --output outputs/planner/eval01 --headless
```

单服务器多卡仍使用 `torchrun ... scripts/train_skill.py --distributed ...` 或 `torchrun ... scripts/train_planner.py --distributed ...`；此次只整理入口，没有为 AE/Flow 新增分布式训练实现。`play_ae.py --help` 展示通用参数，具体回放选项见对应技能的 `--help`。

当前三个 SOTA 文件已恢复为本地 12 月 4 日的 35 Nm 训练结果，训练来源路径与哈希见各自 `provenance.json`。Jump 模型并非按 12 月 6 日更新的 GoalGrid 配置训练；新旧命令语义、物理配置及 AE 数据哈希需匹配后再比较效果。


`outputs/` 仅发布 `sota_model/`，其余模型、数据集、训练日志和评估结果保留本地。短测和临时产物集中在 `outputs/`，清理前确认范围，保留正式模型及其过程记录。

详细资料：[技能训练](docs/training.md) · [动作数据与 PCA](docs/action_dataset_pca.md) · [共享 AE](docs/action_autoencoder.md) · [验证记录](docs/validation.md) · [来源记录](docs/sources.json) · [第三方许可](third_party/README.md)

训练与回放的电机配置保持一致：均使用 Unitree 执行器、1～4 个物理步指令延迟及跨组延迟对齐，并保留相同的电机增益、关节摩擦随机化。相机、指令遍历、观测噪声及其他环境随机化仍按各自训练/回放设置执行。
