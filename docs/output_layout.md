# 本地训练与发布目录

| 路径 | 用途 |
| --- | --- |
| `outputs/gait/`、`outputs/climb/`、`outputs/jump/` | 三个技能的训练记录、配置、续训检查点及指标。Climb 包括 Rough 预训练。 |
| `models/skills/{gait,climb,jump}/` | 新版 Planner 使用 Gait 5000、Climb 5000 和 Jump 6000。每个模型配套 `provenance.json`。 |
| `outputs/planner/skill_v2/` | 运行新版 Planner 后创建，每次训练、续训、评估或回放使用独立子目录。 |
| `outputs/video/` | 保留的技能演示视频。 |
| `artifacts/skills/` | 按训练批次归档的最终权重、配置和指标。`climb_4500/` 单独保存历史对照权重和来源。 |

Jump 的 GoalGrid 参考轨迹位于 `src/go2w_nav/terrain_free_loco/skills/jump/mdp/reference_motions/`，技能和 Planner 都依赖这份数据。

旧版潜空间导航实验独立归档。新版检查点的加载规则和输出文件说明见 [Planner 文档](planner.md)。
