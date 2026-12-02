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
