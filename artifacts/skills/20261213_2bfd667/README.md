# Go2W 技能训练 · 2026-12-13

训练代码为 [2bfd667](https://github.com/JoeJoeOvO/Go2W-Nav/tree/2bfd6671a1f6950b1b6bff9a9f8c17bdd3bb711a)。各阶段使用单卡、4096 个环境、随机种子 42，每轮采样 98,304 步。Climb 混训从本批 Rough 第 5000 轮权重启动。Jump 使用 26 条平地参考轨迹。

| 阶段 | 最终检查点 | 更新轮数 | 逐轮指标 |
|---|---|---:|---|
| Gait | [model_005000.pt](gait/model_005000.pt) | 5000 | [metrics.jsonl.gz](gait/metrics.jsonl.gz) |
| Climb 粗糙地形预训练 | [model_005000.pt](rough/model_005000.pt) | 5000 | [metrics.jsonl.gz](rough/metrics.jsonl.gz) |
| Climb 高台混训 | [model_005000.pt](climb/model_005000.pt) | 5000 | [metrics.jsonl.gz](climb/metrics.jsonl.gz) |
| Jump | [model_006000.pt](jump/model_006000.pt) | 6000 | [metrics.jsonl.gz](jump/metrics.jsonl.gz) |

**复现时注意摩擦配置。** 本批地形静、动摩擦系数均为 1.0。训练时机器人材质系数在 [0.50, 1.25] 内采样。后续代码将地形系数改为 0.8，直接用新版本回放会改变接触条件。比较策略表现时应使用相同的环境配置。

每个目录包含运行参数 `run.json`、环境配置 `env.yaml` 和 PPO 配置 `agent.yaml`。配置副本中的工程路径已改为仓库相对路径，外部 Isaac 资源根目录用 `${ISAAC_NUCLEUS_DIR}` 标注。配置用于查阅，复训时请另指定新的输出目录。指标使用 gzip 无损压缩，每行对应一次更新。

从仓库根目录回放本批 Climb 并读取最后一轮指标：

```bash
run=artifacts/skills/20261213_2bfd667/climb
python scripts/skill/play_climb.py --checkpoint "$run/model_005000.pt"
gzip -dc "$run/metrics.jsonl.gz" | tail -n 1
```

本表按训练结束轮次选取检查点，未按评测成绩筛选。原有发布模型仍位于 `outputs/sota_model/`。
