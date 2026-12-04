# 本地验证记录（2026-11-30）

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

## 暂存产物

`outputs/smoke/`：各阶段短测 checkpoint、配置、指标和 TensorBoard。
`outputs/migration_checks/`：配置/源码对照、PPO 对照、训练回放日志、来源快照和本轮整理辅助脚本。
`outputs/test_tmp_*`、`outputs/pytest_cache_*`：CPU 测试产物。
`outputs/tooling/`：独立安装的格式化工具，不改变训练环境。

以上均被 Git 忽略，并在用户确认前保留。源码目录中的 Python 缓存也属于可清理产物。Isaac Sim 自己的外部日志与缓存不属于项目源码，不应整目录删除而影响其他工作区。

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
- 本机验证（RTX 3090）：CPU `pytest` 通过 `8 passed, 2 skipped`（跳过项依赖 `omni.log`）；在 Isaac Lab 无头 GPU 环境下，`tests/test_unitree_actuators.py` 全部 4 项测试与 4 个任务的训练/回放配置隔离校验均通过，且 `Gait`、`Climb-Pretrain`、`Climb`、`Jump` 训练环境及 `Jump` 回放环境均完成 `num_envs=8` 的创建、`reset()` 与 5 步 `step()` 冒烟测试（确认三组执行器均为 `UnitreeActuator`、关节数 `8/4/4`、PhysX `armature=0.01`、训练期 `time_lags` 跨组对齐且落在 `[1, 4]`、回放期 `time_lags=0`、观测/奖励/力矩全有限）。
- 说明：仓库中已有的 `outputs/sota_model/` 权重训练于先前 `ImplicitActuatorCfg` 配置，不能直接作为 `UnitreeActuatorCfg` 下的重训性能证明。

## 2026-12-03 同步训练与回放电机配置

移除 gait、climb Rough、高台和 jump 回放配置中的零延迟覆盖及延迟对齐禁用；回放继承训练的 1～4 步延迟。移除回放对电机增益和关节摩擦随机化的禁用，电机相关事件继承训练配置。此修改不统一相机、指令分布、观测噪声、质量、恢复系数和外力等其他设置。以上覆盖了此前“回放清零延迟”的约定；已有旧模型未重训。

验证：在本机 Isaac Lab AppLauncher 中分别实例化四个任务的 Train/Play 配置，逐项比较完整 actuator 配置及 align_actuators_delay、randomize_actuator_gains、randomize_joint_friction 三个事件，全部一致。未创建训练环境或运行训练/回放性能测试。

## 2026-12-03 Planner PPO 初步验收

- 新增独立 Planner 模块，occ + 50D proprio + 3D goal → 16D latent → 冻结 Decoder；全部 UnitreeActuatorCfg。
- `tests/test_planner.py` 与 `tests/test_action_ae.py`：5 passed。覆盖 PPO 重放密度、视觉梯度、Decoder 冻结、超时 bootstrap/GAE 边界、点云 reset。
- `outputs/planner/20261203_cpu_smoke_v3`：CPU 九地形 level 0，2 次 PPO 更新、144 samples、checkpoint 成功保存。
- `outputs/planner/20261203_cpu_timeout_v2`：CPU 九地形 level 5，人工缩短 episode 至 0.12 s；18 次超时和重置、2 次更新通过。这个时限仅用于流程测试，不是正式配置。
- `outputs/planner/20261203_cpu_resume_v1`：从上述 checkpoint 恢复至 iteration 3 / 216 samples，optimizer 和课程状态恢复通过。
- GPU 短测在 PhysX 初始化阶段出现 kernel launch 错误；当时有另一个 4096 环境 gait 训练占用约 6.4 GB 显存，原因尚未独立定位。仅停止本次 Planner 进程，保留该 gait 训练。CPU 仿真有 PhysX material-face-index 警告，因此这些结果仅为流程验收；GPU 动力学与正式规模吞吐仍待验证。
- 中间失败目录和日志保留。无已收敛 Planner、无多 GPU 验收、无 BPO 验收。
- `outputs/planner/20261203_cpu_eval_v1`：独立 seed 1042、level 5 的确定性评估入口通过，18 次人工超时 episode 覆盖全部九地形；运行时确认 AE 全部参数/缓冲未变化。汇总见该目录 `validation_results.json`。

## 2026-12-03 下午 GPU / 多卡 Planner 验收

- 本地 RTX 3080：36 envs × 128 rollout，12 updates / 55,296 transitions，222 个 episode 覆盖九地形；保存并恢复至 14 updates / 64,512 transitions。零成功为初始短测结果，不能表明已经学会导航。
- 多卡实现后单卡 2 updates 通过；pytest Planner+AE 共 6 passed。
- 服务器 0/1/3 卡，83 total envs（28/28/27）两轮 NCCL 更新完成，模型参数逐项 bitwise 相同。
- 8096 total envs（2699/2699/2698），horizon16、1 epoch 的容量短测完成，129,536 transitions、每个 rank 的模型参数相同，无 OOM。
- 多卡 checkpoint 恢复至 iteration3 / 3984 transitions 验证通过。容量短测及恢复日志均无 [Error]。
- 修正 CUDA 可见卡重编号与 Vulkan physical GPU 的映射；旧失败/警告日志全部保留。
- 正式任务根目录：服务器 `/home/xjj/Go2W-Nav/outputs/planner_server/20261203_8096env_1000iter`。独立 source 快照，只同步 AE 权重，未调用三个 skill。正式预算 8096 envs / 1000 iter / horizon128，参数与启动脚本保存在本地 `outputs/planner/server_launch_20261203/`。

## 2026-12-03 对齐真机小腿执行器与统一随机摩擦（用户指定）

- 执行器（`src/go2w_nav/common/skill_components/robot.py`）：`legs_calf` 按 Go2W 真机 1.5× 连杆参数恢复为 `effort_limit_sim=35.0`、`Y1=31.5`、`Y2=35.0`（其余 `velocity_limit_sim=20.0`, `X1=11.0`, `X2=20.0`, `Fs=0.3`, `Fd=0.03`, `armature=0.01`, `min_delay=1..4` 及 `legs_hip_thigh`/`wheels` 不变），与 Jump 参考轨迹库 `[23.5, 23.5, 35.0]` 对齐。
- 接触摩擦：公共与 Climb 两份 `base_velocity.py` 的 `LocomotionEventCfg.physics_material` 均改为 `static_friction_range=(0.5, 1.25)`、`dynamic_friction_range=(0.5, 1.25)`，配合 `terrain.physics_material` 静/动摩擦 `1.0`（`multiply` 合成），使三技能及 Planner 统一覆盖等效接触摩擦 `[0.50, 1.25]`；Gait / Climb / Jump 三个 Play 配置恢复 `self.events.physics_material = None`（电机 `1..4` 延迟及增益/关节摩擦随机化继承不变）。

## 2026-12-04 修复 Jump 非跳跃期姿态与无头训练 debug_vis

- `scripts/train.py`：`--headless` 时自动关闭所有 command 的 `debug_vis`，避免无头训练访问远程 S3 `arrow_x.usd` 超时。
- `Go2W-Nav-Jump-v0`（`parkour_jump.py`、`parkour_env_cfg.py`）：开启 `hide_goal_before_active=True`（Actor 在 `active=0` 助跑期隐藏 `[h, dx, dy]`，Critic 保持特权剩余量），地面助跑起点改为标准站姿 `ground_reference_pose=False`，非跳跃期关节约束全部锚定 `default_joint_pos`（`inactive_default_joint_pos` / `inactive_default_thigh_calf`），新增 `inactive_leg_symmetry (-1.0)` 并强化 `inactive_hip (-3.0)`、`inactive_orientation (-5.0)`、`inactive_angular_velocity (-0.5)`、`action_rate (-0.05)`，延长落地收尾 `rolling_exit_duration=2.0 s`（`episode_length_s=12.0`）。
- 落地后收尾与提前退出：启用 `early_rolling_exit_on_stable=True`（`delay=0.30 s`、`latch_stable_success=True`、`latched_stable_duration=0.25 s`），强化 `landing_vz (-6.0)`，新增落地活跃期对称与站姿回正约束 `post_landing_leg_symmetry (-2.0)` 与 `post_landing_default_pose (-1.5)`，抑制落地后劈叉与二次蓄力。
