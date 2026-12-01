# Go2W-Nav

独立训练 Go2W 的三个技能：**gait（含姿态控制）、climb、jump（GoalGrid）**。
当前只包含三技能训练必需部分；没有 Planner、AE、BPO、其他机器人或预训练策略。

## 目录

```text
src/go2w_nav/
├── terrain_free_loco/
│   ├── tasks.py                 # 仅注册三个技能及 climb 前置阶段
│   └── skills/
│       ├── gait/                # 步态、高度、roll/pitch
│       ├── climb/               # Rough 前置阶段与高台阶段
│       └── jump/                # GoalGrid 与参考轨迹库
└── common/
    ├── robots/                  # 共用 USD 资产
    ├── skill_components/        # 经核对相同的任务组件
    └── rl/                      # MLP PPO、训练器及单机多卡同步
scripts/                         # train.py、play.py
tests/                          # CPU 回归与数据完整性测试
docs/                           # 来源、运行说明与验证范围
third_party/                    # 来源与许可
outputs/                        # 本地运行结果，Git 忽略
```

环境任务、奖励、观测顺序、动作缩放和各技能的物理参数按源版本保留。
所有模型均由新项目训练产生；Jump 的参考轨迹是训练数据，不是模型权重。

## 环境

使用已经配置好 Isaac Lab 的 Python 环境。当前本机验证环境为 Python 3.10、Isaac Sim 4.5、PyTorch 2.7.0+cu128，以及现有 Isaac Lab 安装。

```bash
conda activate env_isaaclab
# 以下脚本从本项目 src 导入代码，不会加载其他 OmniBot 工作区。
python scripts/train.py --help
```

也可在专用环境中执行 `python -m pip install -e . --no-deps`。项目安装不代替 Isaac Sim/Isaac Lab 的安装。
详见 [训练说明](docs/training.md)、[验证记录](docs/validation.md) 和 [来源记录](docs/sources.json)。

## 任务

| 任务名 | 用途 |
| --- | --- |
| `Go2W-Nav-Gait-v0` | 含机身高度、roll/pitch 的步态训练 |
| `Go2W-Nav-Climb-Pretrain-v0` | climb 所需 Rough 预训练 |
| `Go2W-Nav-Climb-v0` | 从本项目预训练 checkpoint 继续训练高台 |
| `Go2W-Nav-Jump-v0` | 30 条参考轨迹的 GoalGrid 跳跃 |

原 OmniBot 任务名不作为别名注册。三个技能分别使用自己的网络、优化器、配置和输出目录。

## 测试文件保留约定

短测数据统一放在 `outputs/`，包含日志、临时 checkpoint、TensorBoard 事件、依赖核对快照与测试工具。
Python 也会产生忽略的 `__pycache__`；Isaac Sim 仍有自己的外部日志/缓存目录。
短测结束后列明产物，用户确认后才清理。不要把短测 checkpoint 当成训练完成模型。
