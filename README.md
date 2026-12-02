# Go2W-Nav

独立训练 Go2W 的三个技能：**gait（含姿态控制）、climb、jump（GoalGrid）**。
当前包含三技能训练，以及从选定 SOTA 模型采集动作、进行 PCA 分析的流程；已加入共享 16 维动作 AE 训练与闭环对照；尚未实现 Planner 和 BPO。选定模型发布在 `outputs/sota_model/`；其余运行产物仅保存在本地。

## 目录

```text
Go2W-Nav/
├── src/go2w_nav/
│   ├── terrain_free_loco/
│   │   ├── tasks.py                 # 三技能及 climb 预训练任务注册
│   │   ├── skills/{gait,climb,jump}/ # 独立技能、环境配置及参考轨迹
│   │   ├── datasets/collection.py   # 冻结技能动作采集与来源记录
│   │   ├── autoencoder/model.py     # 共享动作 AE、局部 metric loss
│   │   ├── evaluation/pca.py        # PCA 与留出集重建分析
│   │   ├── evaluation/latent_recording.py # latent 记录工具
│   │   ├── shared_decoder/          # 预留：其他共享 Decoder 实现
│   │   └── configs/                 # 预留：Loco 实验配置
│   ├── multi_terrain_nav/           # 预留：Planner、地形、感知、PPO/BPO
│   └── common/                      # 机器人资产、公共任务组件、PPO
├── scripts/                         # 训练、采集、分析与评估入口
├── tests/                           # PPO、轨迹、PCA 和 AE 回归测试
├── docs/                            # 使用说明、来源与验证记录
├── experiments/{loco,nav,ablations}/ # 预留：实验配置
├── third_party/                     # 来源与许可证
└── outputs/                         # 仅 sota_model/ 发布，其余 Git 忽略
```

三个技能保留各自的奖励、观测顺序和动作接口。当前统一开启自碰撞，小腿力矩上限为 23.5 Nm、速度上限为 20 rad/s，接触静/动摩擦系数为 1.0；求解器迭代次数仍按技能分别配置。gait 的 roll/pitch 指令范围为 ±20°。
Jump 参考轨迹属于必需训练数据，不是策略权重；原参考轨迹与当前执行器限制的差异仍需单独验证。仅 `outputs/sota_model/` 中的选定模型随源码发布，其余模型和正式运行数据不上传。

## 环境

使用已经配置好 Isaac Lab 的 Python 环境。当前本机验证环境为 Python 3.10、Isaac Sim 4.5、PyTorch 2.7.0+cu128，以及现有 Isaac Lab 安装。

```bash
conda activate env_isaaclab
# 以下脚本从本项目 src 导入代码，不会加载其他 OmniBot 工作区。
python scripts/train.py --help
```

也可在专用环境中执行 `python -m pip install -e . --no-deps`。项目安装不代替 Isaac Sim/Isaac Lab 的安装。
详见 [训练说明](docs/training.md)、[动作采集与 PCA](docs/action_dataset_pca.md)、[共享 AE](docs/action_autoencoder.md)、[验证记录](docs/validation.md) 和 [来源记录](docs/sources.json)。

## 任务

| 任务名 | 用途 |
| --- | --- |
| `Go2W-Nav-Gait-v0` | 含机身高度、roll/pitch 的步态训练 |
| `Go2W-Nav-Climb-Pretrain-v0` | climb 所需 Rough 预训练 |
| `Go2W-Nav-Climb-v0` | 从本项目预训练 checkpoint 继续训练高台 |
| `Go2W-Nav-Jump-v0` | 30 条参考轨迹的 GoalGrid 跳跃 |

原 OmniBot 任务名不作为别名注册。三个技能分别使用自己的网络、优化器、配置和输出目录。

## 技能可视化

- `scripts/play_gait.py`：gait 指令遍历可视化。
- `scripts/play_climb.py`：climb 前进速度指令遍历。
- `scripts/play_jump.py`：jump 的 27 组目标指令遍历。

三个脚本独立实现各自的遍历循环，自动选择技能；用法见 [训练与回放说明](docs/training.md)。`scripts/play.py` 另行保留为通用回放工具。

## 动作空间研究流程

1. `scripts/collect_skill_actions.py`：冻结三技能策略，采集动作、状态、指令和数据来源信息。
2. `scripts/analyze_action_pca.py`：按训练/验证/测试划分进行单技能与技能均衡混合 PCA。
3. `scripts/train_action_ae.py`：训练共享 16 维动作 AE，使用技能均衡采样、重建损失和局部 metric loss。
4. `scripts/evaluate_action_ae.py`：在仿真中对照原策略动作和 AE 重建动作的闭环表现。
5. `scripts/analyze_ae_latent.py`、`scripts/plot_skill_latents.py`：分析 latent 距离关系和分布。
6. `scripts/summarize_ae_results.py`：汇总训练及闭环评估结果。

AE 的 Decoder 仅接收 latent，不接收本体状态、指令或技能 ID。16 维 latent 与当前动作维数相同，不能称为降维压缩；重建和闭环保持结果不代表 Planner 性能提升。Planner 和 BPO 尚未实现。

分析绘图依赖可通过 `python -m pip install -e '.[analysis]' --no-deps` 注册；`--no-deps` 不安装依赖，缺失时需在现有环境中安装 `matplotlib` 和 `scikit-learn`。

本地产物按用途归档：`outputs/action_datasets/`、`action_pca/`、`autoencoder/`、`ae_evaluation/`、`latent_visualization/`；技能模型位于 `gait/`、`server/` 和 `sota_model/`，轨迹生成结果位于 `trajectory_generation/`。具体实验结果与适用范围见上述专题文档。

## 测试文件保留约定

短测数据统一放在 `outputs/`，包含日志、临时 checkpoint、TensorBoard 事件、依赖核对快照与测试工具。
Python 也会产生忽略的 `__pycache__`；Isaac Sim 仍有自己的外部日志/缓存目录。
短测结束后列明产物，用户确认后才清理。不要把短测 checkpoint 当成训练完成模型。

## 仓库发布范围

`scripts/` 仅发布 `train.py`、`train_action_ae.py`、`play.py`、`play_gait.py`、`play_climb.py`、`play_jump.py` 六个入口。其他采集、分析及评估脚本仅保留本地；上文和专题文档提到这些脚本时，是完整本地研究流程说明，并非当前公开仓库提供的入口。

`outputs/` 仅发布 `sota_model/`，包含 gait、climb、jump 的 `model_005000.pt` 和 `autoencoder/best.pt`。训练过程、其他 checkpoint、数据集和评估产物不上传。AE 训练仍需自行准备符合格式的数据集。
