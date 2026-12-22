# 本地训练与发布目录

| 路径 | 用途 |
| --- | --- |
| `outputs/gait/`、`outputs/climb/`、`outputs/jump/` | 三个技能的训练记录、配置、续训检查点及指标。Climb 包括 Rough 预训练。 |
| `models/skills/{gait,climb,jump}/` | 双技能 Planner 使用 Gait 5000、Climb 5000。Jump 6000 保留给独立技能和三技能回放。每个模型配套 `provenance.json`。 |
| [models/planner/v3/](../models/planner/v3/README.md) | 16 个单地形、1 个 Mixed 和 1 个梅花桩补训双技能模型及其配置、指标和来源清单。 |
| [models/planner/v4/](../models/planner/v4/README.md) | 16 地形共享四技能（Rolling / Trot / Bound / Climb）通用物理奖励模型（原生 PPO 纯净版 `mixed4096/` 与实机点云扰动延迟版 `variants/pcdr_delay03/`）、指标、来源清单及 16 段 `test` 留出集实跑视频。 |
| `outputs/planner/` | 运行新版 Planner 后创建，每次训练、续训、评估或回放使用独立子目录。 |
| `outputs/video/` | 保留的技能演示视频。 |
| `artifacts/skills/` | 按训练批次归档的最终权重、配置和指标。`climb_4500/` 单独保存历史对照权重和来源。 |

Jump 的 GoalGrid 参考轨迹位于 `src/go2w_nav/terrain_free_loco/skills/jump/mdp/reference_motions/`，独立 Jump 技能使用这份数据。

旧版潜空间导航实验独立归档。新版检查点的加载规则和输出文件说明见 [Planner 文档](planner.md)。
