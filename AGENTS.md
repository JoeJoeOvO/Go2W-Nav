# Go2W-Nav 工作约定

当前实现范围是三个独立技能：含姿态控制的 gait、带 Rough 预训练阶段的 climb、GoalGrid jump。新增范围：从选定 SOTA 模型采集动作并进行 PCA 分析，并训练共享 16 维动作 AE（技能均衡采样、局部 metric loss），开展离线与闭环对照。新增 Planner PPO：Mid360 occ + 50 维本体 + 3 维目标 → 16 维 latent → 冻结 AE Decoder，使用九地形和当前 Unitree 执行器。BPO 和外部比较框架尚未实现。

- 不从原仓库迁移已训练权重；参考轨迹是必需训练数据。
- 只注册 Go2W-Nav-* 任务。使用 go2w_nav 命名空间，不导入其他本地 OmniBot 工作区。
- 保留技能各自的奖励、观测顺序和控制参数；物理设置按真机执行器统一：自碰撞开启、全部执行器采用 `UnitreeActuatorCfg`（髋/大腿 `23.5 Nm / 30 rad/s`、`Y1=21.0/Y2=23.5`，小腿 1.5× 连杆 `35.0 Nm / 20 rad/s`、`Y1=31.5/Y2=35.0`，轮毂 `23.5 Nm / 30 rad/s`、`Y1=18.0/Y2=23.5`，`armature=0.01`、`Fs/Fd`，训练和回放均 `min_delay=1..4` + `align_actuators_delay`，回放继承训练的电机增益与关节摩擦随机化）。求解器迭代次数暂保留。
- 地形与仿真默认材质的静、动摩擦系数共用 `TERRAIN_FRICTION = 0.8`，使用乘法合并。技能训练和 Planner 的训练、评估、回放都在环境启动时随机化机器人材质，范围为 `[0.50, 1.25]`。仅技能回放关闭 `physics_material` 随机化。详见[接触摩擦配置](docs/training.md#技能与-planner-的接触摩擦)。
- 本地单卡和单服务器多卡共用入口；多卡环境数按每卡计算。
- 短测与临时文件集中在 outputs/。向用户说明结果、位置与清理范围，得到明确确认后才能删除；不要覆盖旧测试目录。
- 使用合适的 Isaac Lab 环境执行测试。真实多卡验收需要服务器，不把 CPU 通信测试宣称为 GPU 验收。
- 原仓库作为参考不修改；不得自动提交、推送或发布。

- 发布范围：scripts/ 的 13 个主线入口（技能训练/回放/action 采集，AE 训练/评估/回放，Flow 训练/评估，Planner 训练/回放/评估）纳入版本管理。analysis/、trajectory_generation/、archive/ 仅保留本地。src/ 的 AE、Flow、Planner 实现及相关测试保留；`outputs/` 跟踪发布模型 `sota_model/` 和演示视频 `video/`。单独发布的技能训练批次保存在 `artifacts/skills/` 下，按日期和训练提交区分。
