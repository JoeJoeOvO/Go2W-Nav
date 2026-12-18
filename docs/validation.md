# 本地验证记录

以下按日期保留各次验证使用的参数。文中的 1.0 地形摩擦和早期回放设置仅适用于相应历史版本。当前配置见[技能与 Planner 的接触摩擦](training.md#技能与-planner-的接触摩擦)。

## 2026-11-30 迁移验证

本轮验证的是代码迁移、训练与回放链路，不是完整技能性能。所有 checkpoint 都是本轮短测生成的随机初始化模型，不是原仓库已训练权重。

## 已通过

- 四个训练配置（Gait、Climb-Pretrain、Climb、Jump）与对应源分支展开后的环境配置逐项相等；比较时只归一化包名称和资源路径。对应 Actor、PPO、观测分组、步数及保存间隔也逐项相等。
- 五个实际引用的 Go2W USD 文件与三个源分支逐个哈希相同；未引用的旧描述层未迁移。
- 两个参考库哈希与源记录一致；GoalGrid 加载器成功验证 30 条运动、采样权重与原七条的保留关系。
- 精简 MLP PPO 与原 PPO 在固定 CPU 输入和随机种子下，损失以及更新后的全部参数逐位一致。
- 四项 CPU 回归测试通过：有限损失与实际参数更新；续训/Climb 前置加载的模型及优化器恢复；两进程 Gloo 参数、梯度与学习率同步；参考数据校验。
- 本机 RTX 3080 上，Gait、Climb-Pretrain、Climb、Jump 分别完成 4 环境、1 次 PPO 更新及保存。Climb 从本项目产生的预训练 checkpoint 初始化。
- Gait 从本项目 checkpoint 完成额外一次更新，计数由 1 继续至 2。
- 三技能均加载自己的短测 checkpoint 完成 4 环境、32 步回放。
- 本地仅注册四个 `Go2W-Nav-*` 任务，不注册旧 OmniBot 别名。

## 明确限制

- 本机只有一张 NVIDIA GPU。两进程 CPU 同步测试不等于真实 NCCL 多卡 Isaac 仿真验收。服务器上仍需测试启动、保存、续训和单卡/多卡切换。
- 没有执行完整 5000 次训练，没有给出姿态跟踪、高台成功率、跳跃精度或实机性能结论。
- 原程序使用完整关闭时，本机 Isaac Sim 在回放结束后发生一次退出阶段崩溃；采用其默认快速关闭后回放成功且正常退出。脚本显式打印完成标记；Python 异常会打印 traceback 并以非零状态退出，防止快速关闭掩盖失败。
- 每次续训重建环境，未保存仿真或随机数状态，不承诺逐步确定性恢复。

## 2026-12-02 场景资源更新

公共场景和 Climb 基础场景改用本地 PreviewSurface 材质及无纹理灯光，Jump 地形继承该材质，移除对远端外观资源的依赖。物理材质、奖励和动作配置未改动。此前环境配置一致性结论针对初次迁移版本；此更新存在有意的外观差异。本次仅完成 Python 语法与差异检查，未追加训练或仿真测试。回放专属修改未包含在此次提交中。

## 2026-12-02 统一物理配置（用户指定）

三技能及 Climb 预训练全部开启自碰撞，小腿力矩上限统一 23.5 Nm、小腿关节速度上限统一 20 rad/s。地面与机器人接触材质的静/动摩擦系数固定为 1.0，回放同样应用；关节内部摩擦不作更改。训练中恢复系数随机化保持原值，回放固定为 0。求解器迭代次数保持各技能原值。

本次仅执行语法和差异检查，未启动训练。此前模型与配置一致性验证对应旧物理参数，不能作为新参数下的性能证明。Jump 轨迹库仍保留生成时 35 Nm 小腿力矩的真实元数据，未伪造或重新生成参考轨迹；在 23.5 Nm 下的跟踪能力待验证。

## 2026-12-02 统一更换为 UnitreeActuator（用户指定）

三技能及 Climb 预训练的全部执行器已由 `ImplicitActuatorCfg` 统一替换为 `UnitreeActuatorCfg`（`src/go2w_nav/common/skill_components/unitree_actuators.py`，并由 `jump/robot.py` 复用同一 `GO2W_CFG`）：
- `legs_hip_thigh`：`effort_limit_sim=23.5`, `velocity_limit_sim=30.0`, `X1=15.0`, `X2=30.0`, `Y1=21.0`, `Y2=23.5`, `stiffness=40.0`, `damping=1.0`, `armature=0.01`, `Fs=0.2`, `Fd=0.02`, `Va=0.01`；
- `legs_calf`：`effort_limit_sim=23.5`, `velocity_limit_sim=20.0`, `X1=11.0`, `X2=20.0`, `Y1=21.0`, `Y2=23.5`, `stiffness=40.0`, `damping=1.0`, `armature=0.01`, `Fs=0.3`, `Fd=0.03`, `Va=0.01`；
- `wheels`：`effort_limit_sim=23.5`, `velocity_limit_sim=30.0`, `X1=15.0`, `X2=30.0`, `Y1=18.0`, `Y2=23.5`, `stiffness=0.0`, `damping=0.5`, `armature=0.01`, `Fs=0.1`, `Fd=0.01`, `Va=0.01`。
- 延迟与回放：全部训练任务开启 `min_delay=1, max_delay=4`（5–20 ms）并在 `LocomotionEventCfg` 中注册 `align_actuators_delay`（`mode="reset"`）；四个 Play 回放配置均关闭 `align_actuators_delay` 并将所有执行器 `min_delay=0, max_delay=0`。
- 本机验证（RTX 3090）：CPU `pytest` 通过 `8 passed, 2 skipped`（跳过项依赖 `omni.log`）；在 Isaac Lab 无头 GPU 环境下，`tests/common/test_unitree_actuators.py` 全部 4 项测试与 4 个任务的训练/回放配置隔离校验均通过，且 `Gait`、`Climb-Pretrain`、`Climb`、`Jump` 训练环境及 `Jump` 回放环境均完成 `num_envs=8` 的创建、`reset()` 与 5 步 `step()` 冒烟测试（确认三组执行器均为 `UnitreeActuator`、关节数 `8/4/4`、PhysX `armature=0.01`、训练期 `time_lags` 跨组对齐且落在 `[1, 4]`、回放期 `time_lags=0`、观测/奖励/力矩全有限）。
- 说明：当时的历史发布权重训练于先前 `ImplicitActuatorCfg` 配置，不能直接作为 `UnitreeActuatorCfg` 下的重训性能证明。

## 2026-12-03 同步训练与回放电机配置

移除 gait、climb Rough、高台和 jump 回放配置中的零延迟覆盖及延迟对齐禁用；回放继承训练的 1～4 步延迟。移除回放对电机增益和关节摩擦随机化的禁用，电机相关事件继承训练配置。此修改不统一相机、指令分布、观测噪声、质量、恢复系数和外力等其他设置。以上覆盖了此前“回放清零延迟”的约定；已有旧模型未重训。

验证：在本机 Isaac Lab AppLauncher 中分别实例化四个任务的 Train/Play 配置，逐项比较完整 actuator 配置及 align_actuators_delay、randomize_actuator_gains、randomize_joint_friction 三个事件，全部一致。未创建训练环境或运行训练/回放性能测试。

## 2026-12-03 对齐真机小腿执行器与统一随机摩擦（用户指定）

- 执行器（`src/go2w_nav/common/skill_components/robot.py`）：`legs_calf` 按 Go2W 真机 1.5× 连杆参数恢复为 `effort_limit_sim=35.0`、`Y1=31.5`、`Y2=35.0`（其余 `velocity_limit_sim=20.0`, `X1=11.0`, `X2=20.0`, `Fs=0.3`, `Fd=0.03`, `armature=0.01`, `min_delay=1..4` 及 `legs_hip_thigh`/`wheels` 不变），与 Jump 参考轨迹库 `[23.5, 23.5, 35.0]` 对齐。
- 接触摩擦：公共与 Climb 两份 `base_velocity.py` 的 `LocomotionEventCfg.physics_material` 均改为 `static_friction_range=(0.5, 1.25)`、`dynamic_friction_range=(0.5, 1.25)`，配合 `terrain.physics_material` 静/动摩擦 `1.0`（`multiply` 合成），使三技能及 Planner 统一覆盖等效接触摩擦 `[0.50, 1.25]`；Gait / Climb / Jump 三个 Play 配置恢复 `self.events.physics_material = None`（电机 `1..4` 延迟及增益/关节摩擦随机化继承不变）。

## 2026-12-04 修复 Jump 非跳跃期姿态与无头训练 debug_vis

- `scripts/skill/train_skill.py` 使用 `--headless` 时自动关闭所有 command 的 `debug_vis`，避免无头训练访问远程 S3 `arrow_x.usd` 超时。
- `Go2W-Nav-Jump-v0`（`parkour_jump.py`、`parkour_env_cfg.py`）：开启 `hide_goal_before_active=True`（Actor 在 `active=0` 助跑期隐藏 `[h, dx, dy]`，Critic 保持特权剩余量），地面助跑起点改为标准站姿 `ground_reference_pose=False`，非跳跃期关节约束全部锚定 `default_joint_pos`（`inactive_default_joint_pos` / `inactive_default_thigh_calf`），新增 `inactive_leg_symmetry (-1.0)` 并强化 `inactive_hip (-3.0)`、`inactive_orientation (-5.0)`、`inactive_angular_velocity (-0.5)`、`action_rate (-0.05)`，延长落地收尾 `rolling_exit_duration=2.0 s`（`episode_length_s=12.0`）。

## 2026-12-16 Skill Planner 接口与流程验证

本次检查针对 [Skill Planner](planner.md) 的仿真与训练链路，历史 LatentAction 的成功率和检查点不适用于该接口。

- 三个冻结 Actor 分别加载 Gait 5000、Climb 5000、Jump 6000，输入 66、53、57 维，输出均为 16 维。固定 Jump 探针在平地触发一次并记录一次稳定落地。
- 每类地形分别用独立 Isaac Lab 进程加载 L0–L5，每级一个环境，检查推进、超时与重置。单元测试另覆盖先上台再下台、半身越沟、通道反向退出和下楼负高度等边界。
- 高台连续指令、Gap 条件步态分类均完成单卡 PPO 更新。粗糙地面采用 64+32 高层周期、8 环境、0.64 s 人工超时，检查反复重置、续训、点云扰动和固定等级评估。人工超时只用于验证结算。
- 移除旧版专用测试后，常规测试 53 项通过、11 项在仿真外跳过。启动 Isaac Sim 后执行器测试文件 13 项通过。双进程 CPU/Gloo 在有效样本数为 3/5 和 0/3 时，核对更新后参数一致。
- 未做多卡 GPU、实机、九类正式收敛或不同方法的性能对比。未发布本次短测权重。

## 2026-12-16 工程重构对照

对照基准是本轮开始时的本地 Skill Planner 工作区，包含当时未提交的更改。保持 Planner 与 Mid-360 10 Hz、Skill 50 Hz、仿真 200 Hz。测试不涉及历史 LatentAction 策略。

| 对照项 | 结果 |
| --- | --- |
| Skill 与资产 | `terrain_free_loco/` 全部 58 个文件、`common/` 的 41 个非占位文件、原有 4 个 Skill 脚本、训练结果与视频均通过逐文件 SHA-256 对照。三个冻结模型及原 Climb 4500 模型和来源记录均原样迁移。 |
| 地形与任务 | 九种任务地形及 Flat，6 级 × 4 布局 × 3 个划分，共 720 组。网格顶点、面索引、导航点与坑区逐项一致。10 类地形各推进 36 步，支撑、关卡、故障、超时和成功判定一致。分项奖励与课程升级、降级一致。 |
| 感知与动作 | 固定输入和随机种子，分别比较有无点云扰动的 Mid-360 射线与滑窗栅格。三类指令、Gait 时钟和三个冻结 Actor 的输出一致。 |
| 训练更新 | CPU 单线程对照连续与分类步态、0 维与 4 维位姿补偿的四种组合。初始权重、策略与价值输出、随机与确定性采样、PPO 损失、更新后的参数与 Adam 状态逐张量一致。固定模拟输入下采样缓存、变长决策、SMDP 优势与转移记录一致。 |
| 分布式 | 双进程 CPU/Gloo，各进程有效样本数分别为 3 和 5、0 和 3。两版的损失、更新后权重以及两进程间的权重一致。 |
| GPU 仿真 | RTX 3080，Isaac Lab 无头模式。高台 4 环境、seed 42、horizon 8、lookahead 32、1 个 epoch、batch 16，完成 1 轮和 2 次优化。新版从旧检查点续训至第 2 轮，并完成 6 步固定等级评估。Gap 的 YAML 配置启用分类步态、点云扰动与 1–3 步延迟，短训中完成 12 次人工超时重置。 |
| 自动化测试 | 常规运行 68 通过、11 跳过。启动 Isaac Sim 后单独运行 [执行器测试](../tests/common/test_unitree_actuators.py)，13 项全通过，包含上述全部跳过项。 |

首组高台训练的奖励与技能统计一致，总损失相差 1.10 × 10⁻⁵。旧版独立重复运行的总损失相差 1.05 × 10⁻⁵，新版两次运行相差约 0.00746。限制 cuDNN 算法选择后两版总损失同为 2.9948175，权重最大绝对差约 2.31 × 10⁻⁵。尝试全局强制确定性时，旧版在初始化点云时触发 PyTorch CUDA 索引断言，未将该设置写入工程。以上结果支持固定输入下的逻辑等价，独立仿真进程仍有数值波动。未验证多卡 GPU、长期收敛或实机性能。
