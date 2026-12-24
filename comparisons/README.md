# 06 同类算法对比

06 按研究主题组织实验。每个子目录包含研究问题、方法、代码、结果和复现说明。

## 06_1 跨地形动作重叠

[实验报告与复现步骤](06_1_go2_rough/README.md)使用 Isaac Lab 的 Go2 Rough 策略，比较同一策略在不同地形上输出的动作。方块与随机粗糙地面的动作分布接近，正阶梯与随机粗糙地面则较容易区分。该实验使用 Go2，不能据此推断 Go2W Planner 的通关率。

| 研究内容 | 入口 |
| --- | --- |
| 六类地形的单帧动作与时序 | [action_order](06_1_go2_rough/action_order/README.md) |
| 均衡速度指令下的动作分布 | [cmd_grid](06_1_go2_rough/cmd_grid/README.md) |
| 不同时间窗口的动作分布 | [window_tsne](06_1_go2_rough/window_tsne/README.md) |
| 正阶梯采样量对照 | [ring_expanded](06_1_go2_rough/ring_expanded/README.md) |

采样和分析生成的 `*.npz` 与脚本保存在同一研究目录中，由[本目录的 Git 忽略规则](06_1_go2_rough/.gitignore)排除。新检出仓库可直接查看报告和图表。要重算指标，请先按各实验说明恢复或重新采集数据。

## 新增对比实验

在 `comparisons/` 下为每个研究主题建立子目录。记录算法来源和版本、训练预算、地形与导航设置、成功判据、结果及复现命令。大型数据和权重保留在本地，并在实验说明中标明获取方式。

与 [V3 双技能 Planner](../models/planner/v3/README.md) 对比时，记录终点停车、机身掉沟、轮子落沟和蹬壁的处理方式。新训练保留机身掉沟终止，轮子落沟和蹬壁不再直接终止，蹬壁按程度扣分。当前新训练的规则见 [Planner 文档](../docs/planner.md)。
