# Go2W-Nav 工作约定

第一阶段使用同一组冻结 Gait、Climb、Jump，按单个地形训练和验收独立 Planner。第二阶段研究多地形冲突和 BPO。旧潜空间方案归档在 LatentAction 分支。

- 保持 `terrain_free_loco/` 和 `common/` 的 Skill 训练逻辑、执行器与 Jump 参考轨迹。Planner 侧适配只在 `planner/skill_interface/` 内进行。
- `perception/` 负责 Mid-360，`planner/networks/` 负责 10 Hz 混合策略，底层按 50 Hz 执行。`tasks/` 负责地形与任务，`algorithms/` 负责采样、优化与续训。分地形参数在 `configs/planner/`，奖励和通关判定不依赖技能身份与步态标签。
- 只注册 Go2W-Nav-* 任务。使用 go2w_nav 命名空间，不导入其他本地 OmniBot 工作区。
- 保留技能各自的奖励、观测顺序和控制参数；物理设置按真机执行器统一：自碰撞开启、全部执行器采用 `UnitreeActuatorCfg`（髋/大腿 `23.5 Nm / 30 rad/s`、`Y1=21.0/Y2=23.5`，小腿 1.5× 连杆 `35.0 Nm / 20 rad/s`、`Y1=31.5/Y2=35.0`，轮毂 `23.5 Nm / 30 rad/s`、`Y1=18.0/Y2=23.5`，`armature=0.01`、`Fs/Fd`，训练和回放均 `min_delay=1..4` + `align_actuators_delay`，回放继承训练的电机增益与关节摩擦随机化）。求解器迭代次数暂保留。
- 地形与仿真默认材质的静、动摩擦系数共用 `TERRAIN_FRICTION = 0.8`，使用乘法合并。技能训练和 Planner 的训练、评估、回放都在环境启动时随机化机器人材质，范围为 `[0.50, 1.25]`。仅技能回放关闭 `physics_material` 随机化。详见[接触摩擦配置](docs/training.md#技能与-planner-的接触摩擦)。
- 本地单卡和单服务器多卡共用入口；多卡环境数按每卡计算。
- 短测与临时文件集中在 outputs/。使用独立目录。按统筹约定核对内容、Git 状态及进程占用，清理本次已结束的临时产物，保留真实训练、正式评测、复现、用户指定保留以及用途不明的文件。
- 使用合适的 Isaac Lab 环境执行测试。真实多卡验收需要服务器，不把 CPU 通信测试宣称为 GPU 验收。
- 原仓库作为参考不修改；不得自动提交、推送或发布。

- 入口脚本直接放在 `scripts/skill/` 与 `scripts/planner/` 下，`scripts/` 根目录不保留兼容链接。冻结 Actor 与来源记录位于 `models/skills/`，真实训练结果保留在 `outputs/`，历史归档保存在 `artifacts/skills/`。发布仅由统筹按用户指定范围执行。
