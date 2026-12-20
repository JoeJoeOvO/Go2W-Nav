# Go2W Planner V3

本目录提供 18 份原始最终检查点。模型使用 [Gait 和 Climb](../../skills/) 双技能接口。每份权重配套 `config.json` 和逐轮训练指标 `metrics.jsonl.gz`。[来源清单](manifest.json) 记录 SHA-256、训练基线、批次和环境数。训练指标用于回顾优化过程，留出场景的成绩需单独评测。

| 目录 | 权重 | 时间惩罚系数 |
| --- | --- | --- |
| [single](single/) | 16 个独立 Planner，各 8192 环境、第 500 轮 | Gap 0.3，其余 0.2，含原始梅花桩 |
| [mixed16384](mixed16384/) | 16 地形共享 Planner，4 × 8192 环境、第 2000 轮，取 rank0 | Gap 0.3、梅花桩 0.5，其余 0.2 |
| [variants/stones_time050](variants/stones_time050/stepping_stones/) | 独立补训的梅花桩 Planner，第 500 轮 | 梅花桩 0.5 |

比较相同奖励条件下的梅花桩表现时，请选用补训权重。详见[训练阶段的选型统计](mixed16384/selection.json)和[逐地形奖励配置](mixed16384/terrain_rewards.json)。Mixed 训练基于 `5005ab1` 加多卡补丁，四卡各取 4096 个样本组成全局 16384 的 minibatch。Mixed 的逐地形日志位于 `mixed16384/terrains/`。回放和评估使用权重中保存的参数。恢复四卡训练仍需原始归档的全部 rank 目录。

在仓库根目录使用以下命令。加上 `--check` 可在 CPU 上验证加载，不启动图形界面。

```bash
python scripts/planner/play_planner.py --root models/planner/v3 --terrain gap
python scripts/planner/play_planner.py --root models/planner/v3 --mixed 16384 --terrain gap --iteration 2000
python scripts/planner/play_planner.py --checkpoint models/planner/v3/variants/stones_time050/stepping_stones/checkpoint_000500.pt
```
