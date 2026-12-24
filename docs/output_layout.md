# 本地训练与发布目录

| 路径 | 用途 |
| --- | --- |
| `outputs/gait/`、`outputs/climb/`、`outputs/jump/` | 三个技能的训练记录、配置、续训检查点及指标。Climb 包括 Rough 预训练。 |
| `models/skills/{gait,climb,jump}/` | 双技能 Planner 使用 Gait 5000、Climb 5000。Jump 6000 保留给独立技能和三技能回放。每个模型配套 `provenance.json`。 |
| [models/planner/v3/](../models/planner/v3/README.md) | 16 个单地形、1 个 Mixed 和 1 个梅花桩补训双技能模型及其配置、指标和来源清单。 |
| [models/planner/v4/](../models/planner/v4/README.md) | 16 地形共享四技能（Rolling / Trot / Bound / Climb）通用物理奖励模型（原生 PPO 纯净版 `mixed4096/` 与实机点云扰动延迟版 `variants/pcdr_delay03/`）、指标、来源清单及 16 段 `test` 留出集实跑视频。 |
| `outputs/planner/PPO/` | Hybrid PPO 的单地形和 Mixed 训练结果。归档 `20261219_v3/` 含 16 个单地形策略、Mixed 的训练记录及分析报告。 |
| `outputs/planner/BPO/` | 预留给 BPO 后训练结果。作为锚点的 PPO 原始批次保留在 PPO 目录。 |
| `outputs/video/` | 技能演示、Planner 回放、对比视频和配套命令记录。 |
| [comparisons/](../comparisons/README.md) | 06 的对比研究。每项研究的代码、图表、数据和复现说明放在同一子目录下。[Go2 动作重叠实验](../comparisons/06_1_go2_rough/README.md)的 NPZ 数据仅保留在本地。 |
| `artifacts/skills/` | 按训练批次归档的最终权重、配置和指标。`climb_4500/` 单独保存历史对照权重和来源。 |

新训练、续训和评测请用 `--output` 指定算法目录下的独立批次路径。服务器对应目录为 `$GO2W_RUNS/planner/PPO/` 和 `$GO2W_RUNS/planner/BPO/`。

历史记录中的原始路径保留不变。查找旧 PPO 批次时，将 `planner/<批次名>/` 换成 `planner/PPO/<批次名>/`。服务器中仍被进程占用的批次通过该目录下的相对链接访问，原路径继续用于写入。

本地 `outputs/` 不随 Git 分发。新检出仓库可以直接使用 `models/planner/v3/` 中的发布权重，回放示例见[项目 README](../README.md#已发布模型与快速回放)。

Jump 的 GoalGrid 参考轨迹位于 `src/go2w_nav/terrain_free_loco/skills/jump/mdp/reference_motions/`，独立 Jump 技能使用这份数据。

旧版潜空间导航实验独立归档。新版检查点的加载规则和输出文件说明见 [Planner 文档](planner.md)。
