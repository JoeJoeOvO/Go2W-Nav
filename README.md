# Go2W-Nav

Go2W-Nav 是基于 Isaac Lab 的 Unitree Go2W 轮足机器人学习框架，包含 **Terrain-Free Loco** 和 **Multi-Terrain Nav** 两部分：

- **Terrain-Free Loco**：独立训练 Gait、Climb、Jump 技能，采集策略动作，学习共享动作 Autoencoder（AE）和 Normalizing Flow 先验。
- **Multi-Terrain Nav**：使用占据栅格、本体状态和三维目标训练 Planner，通过冻结的 AE Decoder 生成动作，支持直接 latent 映射和 Flow 映射。

当前训练算法为 PPO，支持技能与 Planner 的单 GPU、单服务器多 GPU 训练。BPO 尚未实现。

## 方法与复现流程

```text
独立技能训练 → 冻结技能 → Action 数据采集 → 共享动作 AE
                                              │
                                              ├─→ 直接 latent Planner
                                              └─→ Normalizing Flow → Flow Planner
```

AE 学习的是动作表示：`action → Encoder → latent → Decoder → action`。Decoder 不接收本体状态、运动指令或技能 ID。导航阶段由 Planner 根据本体状态、占据栅格和目标选择 latent；使用 Flow 时，再经冻结 Flow 的逆映射进入 AE latent 空间。

建议先完成技能回放和 AE 闭环评估，再训练 Planner。低重建误差或良好的 latent 分布拟合，并不等同于机器人闭环控制效果。

## 安装

需要先准备可运行的 Isaac Sim / Isaac Lab 环境及 NVIDIA GPU。本项目不会自动安装 Isaac Sim / Isaac Lab。已有实验使用 Python 3.10 和 PyTorch 2.7.0+cu128；Isaac Lab 的接口随版本变化，复现时应记录实际使用的版本或提交。

在配置好 Isaac Lab 的 Python 环境中执行：

```bash
git clone https://github.com/JoeJoeOvO/Go2W-Nav.git
cd Go2W-Nav
python -m pip install -e . --no-deps
```

项目依赖见 `pyproject.toml`。`--no-deps` 用于保留已有 Isaac Lab 环境的依赖组合；按需安装缺少的包。Flow 评估还需要：

```bash
python -m pip install matplotlib scikit-learn scipy
```

下文命令均在项目根目录运行，`python` 应指向 Isaac Lab 环境。输出目录使用新的运行名；多个入口会拒绝覆盖已有目录。环境数量是示例配置，可根据显存调整。

## 预训练技能

仓库附带以下检查点，模型来源、训练轮数和 SHA-256 记录在各目录的 `provenance.json` 中。

| 技能 | 检查点 | 训练配置 |
| --- | --- | --- |
| Gait | `outputs/sota_model/gait/model_005000.pt` | 5000 轮，vx ±3 m/s、vy ±1 m/s，包含姿态控制 |
| Climb | `outputs/sota_model/climb/model_004500.pt` | Rough 预训练后进行 75% Rough / 25% 高台混合训练，4500 轮 |
| Jump | `outputs/sota_model/jump/model_006000.pt` | GoalGrid，6000 轮，命令版本 4 |

三个模型均使用 Unitree 执行器，小腿标称力矩限制 35 Nm、速度限制 20 rad/s。AE、Flow 和 Planner 检查点及动作数据集需按下述流程生成。

快速回放：

```bash
python scripts/play_gait.py --checkpoint outputs/sota_model/gait/model_005000.pt --device cuda:0
python scripts/play_climb.py --checkpoint outputs/sota_model/climb/model_004500.pt --device cuda:0
python scripts/play_jump.py --checkpoint outputs/sota_model/jump/model_006000.pt --device cuda:0
```

三个回放入口默认提供手动控制界面。添加 `--sweep --cycles 1` 可自动遍历一轮指令；无界面运行使用 `--headless` 并设置有限的 `--cycles`，Jump 也支持 `--steps`。

## 1. 训练技能

三个技能使用独立策略和优化器。入口为 `scripts/train_skill.py`，任务统一以 `Go2W-Nav-` 命名。

### Gait：运动与姿态控制

```bash
python scripts/train_skill.py \
  --task Go2W-Nav-Gait-v0 \
  --num-envs 4096 --updates 5000 --seed 42 \
  --device cuda:0 --headless \
  --output outputs/gait/run01
```

Gait 在平地上学习 rolling、trot 和 bound。训练指令包括：

| 指令 | 范围或设置 |
| --- | --- |
| 前后速度 vx | −3～3 m/s |
| 侧向速度 vy | −1～1 m/s |
| 转向角速度 | −π～π rad/s；部分环境使用目标航向反馈 |
| 机身高度 | 0.22～0.46 m |
| Roll / Pitch | 各 ±20° |
| 步频 | 1.5～4 Hz |
| 抬脚高度 | 0～0.1 m；rolling 为 0 |

连续指令在范围内随机采样，每 10 秒重采样。步态类别和站立事件离散采样，训练不使用回放脚本的固定遍历档位。

### Climb：Rough 预训练与高台训练

```bash
# 阶段一：Rough 预训练
python scripts/train_skill.py \
  --task Go2W-Nav-Climb-Pretrain-v0 \
  --num-envs 4096 --updates 5000 --seed 42 --headless \
  --output outputs/climb/pretrain01

# 阶段二：高台训练
python scripts/train_skill.py \
  --task Go2W-Nav-Climb-v0 \
  --pretrain-checkpoint outputs/climb/pretrain01/model_005000.pt \
  --num-envs 4096 --updates 5000 --seed 42 --headless \
  --output outputs/climb/run01
```

高台阶段加载预训练网络及优化器状态，阶段内更新计数从零开始。Climb 高台训练必须提供预训练或续训检查点。

### Jump：GoalGrid 跳跃

```bash
python scripts/train_skill.py \
  --task Go2W-Nav-Jump-v0 \
  --num-envs 4096 --updates 6000 --seed 42 --headless \
  --output outputs/jump/run01
```

GoalGrid 参考轨迹库随源码分发，位于 `skills/jump/mdp/reference_motions/`。轨迹库用于训练和环境构建，不是策略检查点。

### 单服务器多卡

四张 GPU、每卡 1024 个环境，总计 4096 个环境：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun \
  --standalone --nnodes=1 --nproc-per-node=4 \
  scripts/train_skill.py --distributed \
  --task Go2W-Nav-Gait-v0 \
  --num-envs 1024 --updates 5000 --seed 42 --headless \
  --output outputs/gait/multigpu01
```

技能训练的 `--num-envs` 是每卡环境数。其他技能替换任务名、更新次数和输出目录；Climb 仍需相应的预训练检查点。

### 恢复训练

```bash
python scripts/train_skill.py \
  --task Go2W-Nav-Gait-v0 \
  --checkpoint outputs/gait/run01/model_005000.pt \
  --num-envs 4096 --updates 1000 --headless \
  --output outputs/gait/resume01
```

`--updates` 表示本次额外更新次数。恢复训练会重建环境，不保证与未中断训练逐步一致。技能训练默认每 500 轮保存检查点，结束时也会保存；训练目录包含环境配置、PPO 配置、运行参数、JSONL 指标和 TensorBoard 记录。

```bash
tensorboard --logdir outputs/gait
```

## 2. 采集技能动作

采集冻结技能策略的确定性输出。数据是执行器缩放前的 **16 维原始动作**：12 维腿部位置动作和 4 维轮速动作。

下面使用附带模型，每个技能在独立进程中采集：

```bash
for skill in gait climb jump; do
  checkpoint="outputs/sota_model/${skill}/model_005000.pt"
  if [ "$skill" = climb ]; then
    checkpoint="outputs/sota_model/climb/model_004500.pt"
  elif [ "$skill" = jump ]; then
    checkpoint="outputs/sota_model/jump/model_006000.pt"
  fi
  python scripts/collect_skill_actions.py \
    --skill "$skill" --checkpoint "$checkpoint" \
    --num-envs 64 --steps 4000 --seed 42 --headless \
    --output "outputs/action_datasets/run01/${skill}"
done
```

也可替换为自行训练的检查点。采集器关闭观测噪声，保留训练环境的物理随机化；Jump 关闭自适应轨迹重采样，但仍包含参考状态初始化，因此采集结果不能直接当作地面起跳成功率。

每个技能目录包含 `manifest.json`、动作分片、环境配置和 episode 记录。训练/验证/测试按环境流划分，同一个 episode 不跨集合。Manifest 记录数据与技能模型的哈希、动作接口和控制周期。

## 3. 训练、评估与回放 AE

```bash
python scripts/train_ae.py \
  --data outputs/action_datasets/run01 \
  --output outputs/autoencoder/run01 \
  --latent-dim 16 --epochs 100 --batch-size 3072 \
  --metric-weight 0.05 --seed 42 --device cuda:0
```

AE 使用技能均衡采样、动作重建损失和局部距离保持损失。默认结构为 `16 → 128 → 64 → latent → 64 → 128 → 16`，latent 使用 tanh。`--latent-dim` 可调整维度，Planner 当前支持 8、12、16 维。

训练输出包括 `best.pt`、`config.json`、`metrics.jsonl` 和 `test_report.json`。`best.pt` 按验证集重建指标选择。AE 和 Flow 当前使用单设备训练入口，不支持 DDP 或训练续跑。

### 闭环对照评估

使用相同技能检查点和随机种子，分别运行原策略与 AE 重建动作：

```bash
for mode in original ae; do
  python scripts/evaluate_ae.py \
    --skill gait --mode "$mode" \
    --checkpoint outputs/sota_model/gait/model_005000.pt \
    --ae outputs/autoencoder/run01/best.pt \
    --num-envs 64 --seed 31415 --headless \
    --output "outputs/autoencoder/eval_gait_${mode}"
done
```

Climb、Jump 替换 `--skill` 和对应检查点。评估会检查技能模型哈希及动作接口；换用新技能模型后，应重新采集数据并训练匹配 AE。

### AE 回放

```bash
python scripts/play_ae.py \
  --skill gait \
  --checkpoint outputs/sota_model/gait/model_005000.pt \
  --ae outputs/autoencoder/run01/best.pt \
  --sweep --cycles 1 --device cuda:0
```

`play_ae.py` 复用所选技能的回放环境，附加参数传给对应 `play_<skill>.py`。闭环评估使用训练环境，回放使用 Play 环境，两者随机化条件不同。

## 4. 训练与评估 Normalizing Flow

Flow 在冻结 AE 编码的 latent 上学习分布先验，数据预处理仅使用训练集拟合。

```bash
python scripts/train_flow.py \
  --data outputs/action_datasets/run01 \
  --ae outputs/autoencoder/run01/best.pt \
  --output outputs/flow/run01 \
  --epochs 60 --device cuda:0

python scripts/evaluate_flow.py \
  --run outputs/flow/run01 \
  --ae outputs/autoencoder/run01/best.pt \
  --output outputs/flow/eval01
```

训练保存 `best.pt`、配置、训练指标、各技能 latent 数据和训练报告。评估读取整个训练目录，因此请保留 latent 数据及 `training_report.json`，而不仅是 `best.pt`。

Flow 评估为离线分布与生成样本诊断，不运行物理仿真。Flow 检查点绑定 AE 哈希，不能任意搭配其他 AE。

## 5. 训练、回放与评估 Planner

Planner 输入占据栅格、50 维本体状态和 3 维目标，输出 latent 动作。环境包含楼梯、反向楼梯、箱体、随机粗糙地形、上下坡、gap、低矮通道和高台九类地形，支持连续三维目标与跨地形采样。

### 直接 latent 映射

```bash
python scripts/train_planner.py \
  --ae outputs/autoencoder/run01/best.pt \
  --num-envs 1024 --iterations 2000 \
  --horizon 24 --save-interval 100 --seed 42 --headless \
  --output outputs/planner/direct01
```

### Flow 映射

创建运行配置，指定与 AE 配套的 Flow：

```bash
mkdir -p outputs/planner
cat > outputs/planner/flow_config.json <<'JSON'
{
  "action_mapping": "flow",
  "flow_path": "outputs/flow/run01/best.pt",
  "flow_bound": 0.0
}
JSON

python scripts/train_planner.py \
  --ae outputs/autoencoder/run01/best.pt \
  --config outputs/planner/flow_config.json \
  --num-envs 1024 --iterations 2000 \
  --horizon 24 --save-interval 100 --seed 42 --headless \
  --output outputs/planner/flow01
```

`flow_bound=0` 使用无界 Flow 输入；正值启用有界映射。其他配置见 `PlannerConfig` 和 [Planner 文档](docs/planner.md)。AE Decoder 与 Flow 在 Planner 训练期间保持冻结。

### 单服务器多卡

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun \
  --standalone --nnodes=1 --nproc-per-node=4 \
  scripts/train_planner.py --distributed \
  --ae outputs/autoencoder/run01/best.pt \
  --total-envs 4096 --iterations 2000 \
  --horizon 24 --save-interval 100 --seed 42 --headless \
  --output outputs/planner/multigpu01
```

Planner 的 `--total-envs` 表示所有 GPU 的总环境数，不能与 `--num-envs` 同时使用。多卡结果写入各个 `rank<N>/` 目录。

### 回放与评估

```bash
python scripts/play_planner.py \
  --checkpoint outputs/planner/direct01/last.pt \
  --level 0 --device cuda:0 \
  --output outputs/planner/play01

python scripts/evaluate_planner.py \
  --resume outputs/planner/direct01/last.pt \
  --eval-level 0 --eval-seed 1042 --eval-steps 1500 --headless \
  --output outputs/planner/eval01
```

多卡检查点路径使用相应的 `rank<N>/last.pt`。评估采用确定性策略动作，不更新参数，保存 episode 记录及按地形汇总的结果。恢复训练使用 `train_planner.py --resume ... --iterations ...`；多卡恢复可传入包含各 rank 的运行目录。

## 仿真配置

| 项目 | 基础配置 |
| --- | --- |
| 执行器 | `UnitreeActuatorCfg`，包含速度—力矩曲线、摩擦和指令延迟 |
| 髋/大腿、轮毂标称力矩/速度限制 | 23.5 Nm / 30 rad/s |
| 小腿标称力矩/速度限制 | 35 Nm / 20 rad/s |
| 自碰撞 | 开启 |
| 物理步长 / 控制周期 | 0.005 s / 0.02 s |
| 技能与 Planner 接触传感器周期 | 0.005 s |
| 地形基础静/动摩擦 | 1.0 / 1.0 |
| 训练接触静/动摩擦随机化 | 0.50～1.25 |

标称配置不等于所有环境中的实际随机化参数。Jump 额外随机化力矩包络、关节参数及扰动；技能 Play 会关闭部分随机化。各技能的奖励、观测和求解器设置分别保留。复现实验时应同时保存代码版本、模型哈希、环境配置、训练参数和种子。

## 项目结构

```text
Go2W-Nav/
├── scripts/
│   ├── train_skill.py
│   ├── play_gait.py
│   ├── play_climb.py
│   ├── play_jump.py
│   ├── collect_skill_actions.py
│   ├── train_ae.py
│   ├── evaluate_ae.py
│   ├── play_ae.py
│   ├── train_flow.py
│   ├── evaluate_flow.py
│   ├── train_planner.py
│   ├── play_planner.py
│   └── evaluate_planner.py
├── src/go2w_nav/
│   ├── terrain_free_loco/
│   │   ├── skills/{gait,climb,jump}/
│   │   ├── datasets/
│   │   ├── autoencoder/
│   │   ├── latent_flow/
│   │   ├── evaluation/
│   │   └── tasks.py
│   ├── multi_terrain_nav/            导航环境、感知、Planner 与 PPO
│   └── common/                       机器人资产、执行器与公共训练组件
├── outputs/sota_model/               发布的技能检查点及来源记录
├── tests/                            核心逻辑测试
├── docs/                             方法、训练与来源说明
├── third_party/                      第三方来源与许可证
└── pyproject.toml
```

训练、数据采集和评估结果按项目写入 `outputs/`，除选定 SOTA 模型和 `outputs/video/` 中的三个演示视频外不纳入版本管理。开发辅助脚本和历史实验不属于上述公开复现入口。

## 文档与来源

- [技能训练](docs/training.md)
- [动作数据与 PCA](docs/action_dataset_pca.md)
- [共享动作 AE](docs/action_autoencoder.md)
- [Planner](docs/planner.md)
- [验证记录](docs/validation.md)
- [源码来源](docs/sources.json)
- [第三方组件与许可证](third_party/README.md)


## Conditional Flow Planner 模型与视频

`outputs/sota_model/conditional flow planner/model_007600.pt` 为第 7600 轮、12 维 Conditional Flow Planner 检查点，包含回放所需的 AE、条件 Flow 和初始三帧 latent 历史。来源及哈希记录在同目录 `provenance.json`。

```bash
python scripts/play_planner.py \
  --checkpoint "outputs/sota_model/conditional flow planner/model_007600.pt" \
  --output outputs/visualizations/conditional_planner_play \
  --all-terrains-route
```

三个录制视频位于 `outputs/video/`，通过 Git LFS 保存。安装 Git LFS 后，在仓库运行 `git lfs install` 和 `git lfs pull` 下载原视频。视频保留录制时的内容，不代表第 7600 轮检查点的重新评估。
