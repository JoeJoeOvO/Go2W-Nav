# Latent Planner PPO

当前模块为 `src/go2w_nav/multi_terrain_nav/`。使用当前 `GO2W_CFG` 的全部 UnitreeActuatorCfg，保留自碰撞、力矩速度包络、armature、摩擦、1–4 步延迟、reset 延迟对齐，以及启动时的关节摩擦和电机增益随机化。训练和评估使用同一物理配置。没有修改 skill 的奖励或训练入口。

Planner 的九类地形均使用 0.8 的静、动摩擦系数。训练、评估和回放共用同一套环境配置，机器人材质的静、动摩擦系数在启动时从 [0.50, 1.25] 内采样，回合重置时不重新采样。即使回放单台机器人，名义接触摩擦也仍在 [0.40, 1.00] 范围内。技能回放则固定为 0.64，详见[接触摩擦配置](training.md#技能与-planner-的接触摩擦)。

## 当前流程 · 20261214_prior16

[训练、评测和回放命令](../README.md#5-planner-训练)使用同一套冻结的 [AE、三帧条件流和初始化历史](../outputs/sota_model/conditional_flow/PLANNER_HANDOFF.txt)。新训练指定单个地形，每类独立初始化策略、价值网络、优化器和课程。保留 `--terrain mixed` 做连续导航对照。已退役的无条件 Flow 检查点无法在当前入口恢复。

### 策略与动作

- 50 Hz 控制，200 Hz 物理仿真，10 Hz 更新 OCC。局部体素张量为 `[N,2,18,32,48]`，分辨率 0.1 m，两个通道为融合占据和当前已知区域。仿真使用真值位姿。
- 状态分支按顺序拼接 50 维本体、48 维原始历史和 3 维相对目标。目标经 yaw 旋转到局部系，除以 `[16,16,4]` 后裁剪至 ±2。历史按旧到新展开。模型内部标准化。
- 新建条件流策略默认开启 `state_dependent_std=true`。均值与 log_std 分别由两个线性层从同一份 128 维融合特征预测，均依赖 OCC、本体、目标和三帧历史 H。两层权重和偏置初始均为零，初始策略为标准高斯。每维 `σ=exp(clamp(log_std, -5, 1))`。未记录此选项的旧检查点以及显式设为 false 的对照组使用全局可学习的逐维 log_std。
- 默认设置为 `action_mapping=flow`、`conditional_flow=true`、`flow_activation=tanh`、`flow_bound=0`，直接令 `w=x`。PPO 保留采样值 x 和对应的高斯对数概率，更新时用采样当步保存的观测及 H 重算均值和标准差。均值回放取 x=μ。
- `flow_policy_std_mean` 记录平均 σ。`flow_policy_std_across_envs` 先按维度在本进程并行环境间计算 σ 的总体标准差，再对维度和采集步求平均。值大于零表示不同环境的探索尺度有差异。单环境下该指标恒为零。
- `z=flow.inverse(w,H)`、`action=ae.decode(z)`。每步追加 z。物理重置仅恢复对应环境的三帧零动作编码、上步动作和 OCC。仅切换目标时保留历史和物理状态。时间截断在重置前取末状态价值，GAE 不跨回合。
- 训练目录保留配置、先验哈希、环境和动作接口、每轮指标、逐任务日志及内嵌冻结模型的检查点。续训恢复策略、优化器、课程与计数，物理轨迹从下一次尝试开始。

### 单地形任务

每次训练只生成指定的一类地形。地图由 6×9 个 16 m × 16 m 的地块组成。L0–L5 每档 9 块，档内随机采样几何参数，打乱地块位置。地图在启动时生成，同一种子和划分可复现。物理重置时从当前 L 档随机选一块，在该块固定平地出生，起点周围用 9 条射线检查支撑面。新单地形训练默认开启 `forward_goal_curriculum`。Gap 从西南象限朝东北出发（yaw = 45°），其余八类固定朝 +X（yaw = 0°）。显式关闭该选项或加载缺少该字段的旧检查点时，沿用随机出生朝向和全方向采点。

成功后从机器人实际位置继续采样，保持地块、朝向、速度、OCC 和动作历史。候选点来自 0.2 m 网格，与地块外边界至少相距 1 m。按实际支撑面确定目标高度，通常为地面加 0.43 m，通道内取 0.43 m 和净高减 0.16 m 中较小者。只指定目标区域，不指定运动方式或固定途径点。

| `--terrain` | 起点与目标规则 |
|---|---|
| `pyramid_stairs`、`pyramid_stairs_inv` | 从中心平地出发，向外分别下楼、上楼 |
| `hf_pyramid_slope`、`hf_pyramid_slope_inv` | 从中心平地出发，向外分别下坡、上坡 |
| `boxes`、`random_rough` | 从中心平地出发，在本块内采样 |
| `gap` | 从西南格的几何中心出发。每段只选共边相邻格，禁止对角目标。C0、C1 取相邻格中心，C2、C3 在中心沿两轴分别放宽至 ±0.8 m、±1.6 m，C4 可选相邻格内全部合法点。目标距沟沿至少 0.8 m。 |
| `low_pass` | 从 (−6.5, 0) 出发，先到顶板下中段。依据实际入口锁定另一端，外部目标沿通道延伸，越过出口至少 0.8 m。必须连续经过顶板下方并从对侧穿出。下一段从当前一侧重新进通道。 |
| `high_platform` | 从 x = −6.5 m、y 与台面中心对齐的位置出发。C0、C1 沿中线到台面中央，再从对面下台。C2 起在台面上随机取点，按上台来向在远侧半平面随机选下台点，允许斜向和侧边落地。 |

以上三类路线随 `forward_goal_curriculum` 一起启用。区域规则优先于距离和角度。Gap 相邻格中心相距约 8 m，低档通常会触发距离放宽。旧检查点保留原来的出生位置和采样、判定方式。

### 距离、方向和难度课程

- 初始为 L0、C0。目标三维直线距离下限 0.5 m，C0–C4 上限依次为 1.5、3、5、8 m 和地块内不限。若本段没有合格点落在上限内，临时将上限放宽至最近合格点距离加 0.5 m，记录 `distance_extended`。例如 Gap 从出生点跨沟必然超过 C0。区域与边界约束始终保留。
- 开启方向课程后，在满足上述约束的点中按机身前方的水平夹角筛选，再均匀随机采样。C0–C4 依次优先选取 ±45°、±60°、±90°、±135° 和全方向的点。优先范围内无点时，先尝试前半平面，再放开到所有合格点。首段用出生朝向，后续每次换点用当时的机身朝向，不旋转机器人。`episodes.jsonl` 分别记录出生角 `spawn_yaw` 和当前段起始角 `segment_yaw`，单位为弧度。
- 每个环境按目标段成功率独立更新。每 8 段结算一次 C，至少 6 次成功升一级，至多 2 次成功降一级。L 在物理重置且累计至少 8 段时结算，成功率 ≥75% 升一级、≤25% 降一级。关闭 `distance_curriculum` 可固定 C，关闭 `curriculum` 同时固定两者。
- 单段默认限时 30 s，连续物理回合上限 120 s。未达标超时会物理重置，不能跳过指定区域。跌倒、掉坑、越界均结束回合。机体中心或任一接地轮中心在任一水平轴上距地块中心达到 7.95 m 即越界。

### 单地形奖励与终止

以下默认值在新建单地形训练时生效，可通过 JSON 覆盖。混训对照保留原配置。续训、评测和回放继承检查点的设置，旧检查点不会自动启用停滞检测或目标超时惩罚。

- 每步按同一目标的三维距离差计算 `2 × (上一步距离 − 当前距离)`，后退仍有负奖励。时间成本为每秒 0.1。成功后奖励 10 并从实际位置换点，正常换点不截断 PPO 回报。
- 对 AE 解码的 16 维控制指令按维度计算 `Δa = (a_t − a_{t−1}) / AE.scale`。每个控制步扣除 `0.01 × mean(Δa²) + 0.005 × mean((Δa_t − Δa_{t−1})²)`，权重对应 `smoothness_weight` 和 `second_difference_weight`。物理重置仅清空对应机器人的历史，首步一阶差分沿用零指令作为起点，二阶差分从第 3 条指令开始计分。正常换目标保留历史。未包含二阶权重的旧检查点默认该项为零。
- 按秒计的正则项在每步乘 0.02。电机负载、机身碰撞、关节软限位、非期望接触权重依次为 0.05、1、1、0.5。超过 35° 的倾斜权重为 0.5，机身横滚和俯仰角速度权重为 0.01，腿部关节加速度权重为 1e-6，髋关节偏移权重为零。
- 单地形训练在 `metrics.jsonl` 的 `motion_metrics` 记录以上十项的未加权均值，`regularization_costs` 记录对应的每步平均扣分。一阶和二阶差分的键分别为 `smoothness` 和 `second_difference`。
- 停滞计时按环境独立维护。每次生成目标时，参考距离和最近距离都设为当前三维距离。最近距离比参考距离至少小 0.15 m 时，更新参考距离并重新计时。后退再回到原处不会刷新计时。连续 10 s（500 步）没有这样的进展，判为停滞。最近距离只用于检测与记录。设置 `stagnation_seconds=0` 可关闭检测。

| 事件 | 一次性奖励 | PPO 处理 |
|---|---:|---|
| 跌倒、越界、掉坑 | −10 | 失败终止，重置 |
| 单目标满 30 s 仍未达标 | −5 | 失败终止，重置 |
| 停滞 | −5 | 失败终止，重置 |
| 仅达到连续回合 120 s 上限 | 0 | 时间截断，保留末状态价值，重置 |

同一步只结算一次。物理失败优先，成功时免除停滞及单目标超时惩罚，单目标超时优先于停滞。若成功与 120 s 上限同时发生，保留成功奖励并重置。

### 判据与复核

- 稳定到点 `reached` 要求三维距离小于 0.5 m、高度误差小于 0.15 m、有轮接地且重力投影 z 小于 −0.8。新单地形训练默认连续保持 5 个控制步（50 Hz 下为 0.10 s）。目标段成功 `success` 要求同时持续满足本类支撑条件，决定奖励、换点和课程。Gap 必须经过沟并在目标象限着地，高台至少两轮支撑在指定层，低通道内部目标要求机体中心在两壁内且低于顶板下沿。
- 旧模型评测和回放默认继承检查点的保持时长。两个入口都可用 `--success-hold-steps 5` 按新规则复核，实际步数写入 `manifest.json` 或 `playback.json`。不同保持时长的结果分开报告。
- `passage` 单列成功段中的跨沟落地、上台后下台、从一端进入顶板下并从另一端穿出。新课程中原路退出或绕到出口都不能完成外部目标。普通楼梯、坡面、起伏面只统计到点和目标段成功。完整穿越应结合连续段和回放复核，单个到点不能证明整条路线完成或采用了某种动作。
- 训练、验证和测试分别派生地图种子，保持几何参数范围相同。全局环境编号、物理尝试编号和段序号决定随机抽样，换点时的实际位姿仍受策略和仿真影响。`manifest.json` 记录地图、各块参数、起点、初始朝向与目标。`metrics.jsonl` 分别统计各 L、C 的本进程采样步数。
- 训练与回放写入 `episodes.jsonl`，评测写入 `evaluation.json`。每条 `course_segment` 记录物理尝试 `attempt`、段号 `segment`、是否重置 `episode_end`、地块位置 `slot`、难度 `level`、距离档 `course`、起终点、段内最近距离 `best_distance` 和段末停滞计时 `stagnation_seconds`。结局为 `target`、`fall`、`pit`、`out_of_bounds`、`stagnation`、`goal_timeout` 或 `episode_timeout`。汇总时停滞和单目标超时计入失败，回合截断单列。旧检查点沿用 `timeout`。
- 评测用 `--eval-level`、`--eval-course`，回放用 `--level`、`--course`。对齐两者的 L、C、划分、种子与执行模式。分开报告均值和采样。每环境取前 `--eval-attempts` 个已结束段，默认 1。评估上下台或穿通道至少要覆盖两个连续成功段。步数预算可按每段 1500 步预留，若 `complete=false` 则配额未满。
- 单地形汇总的 `episodes` 为目标段数，`arrivals` 为稳定到点数，`successes` 为成功段数，`passages` 为上述越障次数。混训沿用 `navigation_segment` 口径，分开报告。旧单地形固定路线检查点缺少距离课程状态，无法直接续训。

---

## 历史实现与实验记录

以下保留旧版本的参数、路径与实验背景。当前复现请按上文和仓库 README 操作。

## 网络与接口

- occ：uint8 `[N,2,18,32,48]`，occupied + known。10 cm 体素、原 omni-laser Mid360 32×120 射线及十帧点云融合参数。点云/地图每 100 ms 更新；rollout 缓存 128 维视觉特征，每次 PPO 更新后使缓存失效。PPO minibatch 从原始 occ 重算视觉特征，视觉编码器参与训练。
- 本体：角速度 3×0.2、重力投影 3、相对腿关节位置 12、相对全部关节速度 16×0.05、上一解码动作 16，共 50 维。关节速度遵循 skill 的 asset 顺序，不使用 SDK 顺序。当前不叠加本体历史或观测噪声。
- 目标：yaw 局部坐标中的三维相对目标，除以 `[8,8,2]` 后裁剪至 ±2。目标高度为采样支撑面 + 默认站立根部高度。
- 视觉分支：原 repo1 BEV/CoordConv + ResNet → 128；53 维状态分支 → 128 → 64；拼接 192 → 256 → 128；actor 输出 16 维 Normal 均值及全局可学习 log_std，critic 输出 V。
- 采样 `u ~ Normal`，`z=tanh(u)`，`a=D(z)`。冻结 D 和均值/尺度缓冲，既不调用 skill，也不调用 AE Encoder。PPO 存储 u，使用 pre-tanh 密度计算比率，Jacobian 在比率中抵消；日志中的 entropy 明确是 base Normal 熵。
- 启动时逐项比对选定 AE metadata 的动作关节名称、顺序、尺度、偏移和动作类型，发现不一致直接报错。
- 控制 50 Hz；物理 200 Hz。Actor/critic 都没有额外特权输入。模拟点云融合和目标坐标变换目前使用仿真位姿；实机需要里程计，当前不是实机可部署性的验证。

## 地形、重置与奖励

九类地形每类占相同数量环境，六档难度。rough/pyramid 在中心出生；gap、low_pass、high_platform 在一侧出生。目标在地形中心正 X 方向 6–7 m；正/倒金字塔楼梯使用外侧平坦边缘 7.25–7.5 m，避免最高台阶上的支撑检查无解。rough 横向 ±1 m，后三类 ±0.4 m；检查中心和四个相邻点存在支撑面、局部高度差 <0.15 m，最多重采样 32 次，失败报错。当前任务是中心至边缘/单向跨障导航，尚未覆盖反向、多目标或任意起终点。

每环境累计八个 episode，成功 ≥6 升一级、≤2 降一级，0–5 截断。评估禁用课程。负高度的倒金字塔用相对地形最低基准判断跌落，不能用统一世界 Z 阈值。

每 20 ms 的奖励：

| 项 | 默认值 |
|---|---|
| 接近目标 | `0.5 × (旧平面距离 − 新平面距离)` |
| 成功一次 | +20 |
| 物理失败一次 | −5 |
| 时间成本 | `−0.2 × dt` |
| 解码动作变化 | `−0.002 × mean(((a−a_prev)/AE.scale)^2)` |
| 执行器负荷 | `−0.01 × dt × mean((torque/effort_limit)^2)` |
| base 接触 >10 N | `−0.2 × dt` |

成功需要目标平面距离 <0.5 m、根部高度与目标相差 <0.3 m、至少一个轮接触且姿态 upright，持续 0.2 s。失败包括严重倾覆、越出 tile、掉入低于有效地形的区域。默认 30 s 超时。超时是 truncation，不加物理失败罚；用重置前末状态 V bootstrap，但切断跨 episode 的 GAE。NaN 状态立即停止训练，避免污染 rollout。

初始 PPO：gamma .998、lambda .97、clip .2、LR 3e-4、4 epochs、128 步 rollout、batch128。基础参数在 `config.py`，`--config file.json` 可覆盖 dataclass 字段。当前无 BPO；先验证架构，再在相同任务和样本预算下独立验证 BPO。

## 入口

在仓库根目录，使用已配置好的 Isaac Lab Python 环境，令 `PYTHONPATH=src`。所有输出必须是新目录。

```bash
PYTHONPATH=src /home/joey/miniconda3/envs/env_isaaclab/bin/python scripts/train_planner.py \
  --headless --device cuda:0 --num-envs 36 --iterations 1000 \
  --output outputs/planner/my_run
```

CPU 流程短测可用 `--device cpu --num-envs 9 --horizon 8 --epochs 1 --batch-size 18 --iterations 2`。CPU 短测不代表 GPU 验收，也不代表学会导航。

恢复训练：`--resume <run>/last.pt --output <new-directory> --iterations <additional-iterations>`。保存的 config 默认沿用，恢复不允许改变训练配置；Decoder 随 checkpoint 保存，不依赖后来变动的 sota 文件。恢复策略、optimizer、样本数、课程和 Torch RNG；仿真及点云历史从新 episode 开始，不承诺逐轨迹 bitwise 恢复。

评估：`--evaluate --resume <run>/last.pt --eval-seed 1042 --eval-level 2 --eval-steps 1500 --output <new-directory>`，可不加 `--headless` 查看场景。使用确定性 tanh(mean)，无 optimizer 更新，仍保留 Unitree 物理随机化。建议训练种子 42–46，验证 1042–1046，最终测试 2042–2046，并覆盖六档难度；不同种子只保证几何采样分离，不代表新地形类型泛化。

产物：`config.json`（训练参数）、`environment.yaml`（完整物理配置）、`manifest.json`（接口/Decoder hash/初始点/软件版本）、`metrics.jsonl`（更新损失、KL、样本数）、`episodes.jsonl`（逐地形成功/失败/超时/能量/耗时/终点距离）、`last.pt` 及周期 checkpoint。评估另存 `evaluation.json`。尚无已收敛 Planner 权重，不能从短测推断成功率。

## 文件作用与来源

- `config.py`：可序列化实验参数。
- `environment.py`：Unitree 仿真封装、重置/目标、观测、奖励/终止与课程。
- `pointcloud_occupancy.py`、`geometry.py`：迁移 repo1 的射线和局部点云栅格逻辑；不导入外部工作区。dropout 改为 unknown，避免把缺失回波当成已知空闲。
- `network.py`：迁移 repo1 BEV backbone，新增连续 latent actor/critic。
- `ppo.py`：uint8 CPU rollout 存储、终止 bootstrap、PPO、保存恢复。
- `train.py`：训练/确定性评估统一入口。
- `terrains/nine_terrain.py`：此前已验证的九地形生成器。
- `tests/test_planner.py`：终止处理、梯度传播、点云重置和环境数约束。

repo1 来源：`shang13206/OmniBot` 的 `feature/go2w-skill-planner`，commit `bd595d8746cf8470972ebea399fcc5a031802fd5`。地形参考本地 repo2；其原始工作区不做修改。AE 数据来自执行器切换前的模型；在新 Unitree 动力学下的闭环技能保真仍需另行验证。

## 多卡扩展（2026-12-03）

使用 `torchrun --nproc-per-node=3 scripts/train_planner.py --distributed --total-envs 8096 --iterations 1000`。
`--total-envs` 是全卡合计；`--num-envs` 仍然表示每卡环境数，二者互斥。8096 分配为 2699 / 2699 / 2698，按全局环境 ID 分配九地形，地形数量最多相差 1。

NCCL 同步初始参数、全局 advantage 均值/方差及梯度。每个逻辑 minibatch 按实际样本数加权，支持不等量分片。默认每 epoch 32 个逻辑 minibatch，`batch_size` 现在是限制 CNN 显存的 microbatch 大小，采用梯度累积后再更新一次。KL 超过 target_kl 的 1.5 倍时，全卡一起停止本轮剩余优化，避免大规模 rollout 造成过量更新。传感器/视觉推理按 sensor_batch_size 分批，CPU 预分配 uint8 occ，避免 stack 时双份复制。

各 rank 的配置、manifest、metrics、episode 和 checkpoint 位于 `rank0/`、`rank1/`、`rank2/`。samples 是全卡总数，奖励/episode/地形统计是对应 rank 的本地统计；分析全任务时应合并三个 episode 文件，不能只把 rank0 当全部环境。恢复时传入包含三个 rank 的输出根目录，使用相同卡数。每卡 checkpoint 保存相同模型/optimizer 及各自课程/RNG。

本次正式参数：8096 total envs、1000 iterations、horizon128、epochs4、32 minibatches、microbatch256、LR1e-4、target_kl0.03；总计 1,036,288,000 transitions。权重只使用既有 AE；在线不调用三个 skill 或 Encoder。首次迭代及每 25 次迭代保存 checkpoint，结束保存 last.pt。此运行是 PPO 架构实验，尚未加入 BPO。

## 可视化回放

```bash
python scripts/play_planner.py --checkpoint outputs/planner/server_stopped_20261203/rank0/checkpoint_000001.pt --output outputs/planner/NEW_PLAY --device cuda:0 --tour
```

九个环境分别对应九地形；`--focus 0..8` 固定查看某地形，`--tour` 每十秒切换一次，`--level 0..5` 指定难度。默认运行至关闭窗口，`--steps` 可限制步数。绿色球表示导航目标（根部高度），黄色圆盘表示成功半径。标记不参与碰撞和激光地形网格；episode 重置后标记同步更新。面板显示模型迭代、地形和目标距离。使用确定性 latent 均值及冻结 Decoder，保持 Unitree 执行器设定。`scripts/play_planner.py` 为本地入口，包入口为 `python -m go2w_nav.multi_terrain_nav.play`。

2026-12-03 用户要求停止服务器训练。所有三个 worker 和 torchrun 已停止；当时最新落盘 checkpoint 是 iteration 1（下一次计划在 iteration 25 保存）。已将三个 rank 的 checkpoint、配置和训练统计同步到 `outputs/planner/server_stopped_20261203/`。此回放不能代表 iteration 17 的在线训练状态。

## 连续三维导航（本地任务版本 2）

新训练默认 `navigation_version=2`。旧 checkpoint 没有此字段时，训练恢复和
`play_planner.py` 明确使用版本 1：保留旧目标采样、奖励、观测缩放和到达终止语义。
不能把旧优化器状态无提示地续训为版本 2；新任务应使用新输出目录启动。

- **出生点不变**：仍使用原有 family/level 的安全 origin 和原关节重置规则。
- **连续目标**：到达后保留物理状态、动作历史和点云历史，切换下一个目标；
  到达不是 PPO terminal。每个目标默认限时 30 秒，超时记录失败的导航段后换目标。
  摔倒、越界或整段 120 秒结束才回安全出生点。整段超时仍做价值 bootstrap。
- **目标层次**：一般地形内部支撑面、高台顶部/地面、通道内部/顶板顶部/外部。
  通道内部射线从顶板下方出发；目标 Z 是支撑高度加期望机体高度，净空不足时允许下蹲。
  支撑检查使用五点、允许最高 0.25 米高度变化以保留台阶目标；不是足迹级可达性证明。
- **跨地形**：默认 25% 概率尝试相邻、不同 family 且不高于当前出生课程等级的 tile。
  无可用邻居时留在当前 tile。接缝以多个机器人宽度采样条带检查支撑连续性。
  这保证存在局部接缝候选，不保证整条路径或策略必然能通过；未添加全局路径规划器。
  活动边界改为完整地图，gap 内掉落仍判失败。
- **采样范围**：三维距离 1–28 米；每块地形预生成 384 个候选点，再按净空、支撑面、
  目标类别过滤。候选库随种子变化，避免运行中反复进行大量射线查询。
- **奖励**：距离进度改为三维距离差；切换目标发生在本步奖励和旧目标记录之后。
  保留成功、失败、时间、动作变化、负载和机身接触项；新增倾斜死区（35°）、
  roll/pitch 角速度、腿关节软限位、腿关节加速度、髋关节默认姿态、髋/大腿/小腿接触正则。
  新项均按 `dt` 缩放，不约束固定机体高度或全程垂直速度，轮关节不参与腿部加速度项。
  初始权重仍需正式消融和调参，短测不证明学习效果。
- **统计**：`episodes.jsonl` 中版本 2 的记录是 `navigation_segment`，包含目标 family/level、
  `goal_type`、`source_terrain`、`cross_terrain`、高度误差、`episode_end` 和累计完成目标数。
  `metrics.jsonl` 保留 `per_terrain`，新增 `per_terrain_level`、`per_goal_type` 和每步平均
  `regularization_costs`。不要把混合等级的训练成功率当作固定难度评估结果。

配置示例（通过训练入口的 `--config` 传入 JSON）：

```json
{
  "navigation_version": 2,
  "cross_terrain_probability": 0.25,
  "goal_timeout_seconds": 30.0,
  "continuous_episode_seconds": 120.0,
  "goal_min_distance": 1.0,
  "goal_max_distance": 28.0
}
```

服务器实验使用独立源码快照。版本 2 已单独启动训练；版本 1 的训练结果保留，不能将两种任务的成功率直接混合比较。

## Skill Latent Support Regularization（SLSR）

`latent_support.py` 实现固定参考库上的精确分块 KNN；`calibrate_support.py`
从与当前 AE 匹配的动作数据建立参考库。只使用 train split 建库，validation split
标定阈值，检查环境流互斥；不使用 test 动作标定。检查技能 checkpoint、动作接口和
AE 哈希，参考库与阈值随 Planner checkpoint 内嵌，回放无需参考库。

```bash
PYTHONPATH=src python -m go2w_nav.multi_terrain_nav.calibrate_support \
  --ae outputs/sota_model/autoencoder/best.pt \
  --data outputs/action_datasets/20261203_unitree_v1/formal \
  --output outputs/planner/NEW_SUPPORT --mode per_skill
```

默认每技能 10000 条建库、4000 条验证、k=10、95% 分位数阈值。
距离为原始 16 维 latent 的欧氏距离除以 sqrt(16)，不改变 Decoder 输入。
`global` 使用一个全库阈值；`per_skill` 分别计算距离/阈值后取最小值，表示
三个允许区域的并集，不强制 Planner 选择技能 ID。损失为 `mean(relu(ratio-1)^2)`。
当前策略的 `tanh(mean)` 和 `tanh(mean+std*noise)` 各占一半，参考库无梯度，
采样使用重参数化；不对已存储且无梯度的 rollout action 直接计算辅助损失。
辅助梯度进入 actor 及共享特征网络，可能间接影响 critic 的共享表征。

新训练通过 `--config` JSON 启用，例如：

```json
{
  "latent_support_weight": 0.001,
  "latent_support_path": "outputs/planner/NEW_SUPPORT/support.pt"
}
```

0.001 仅为待调试初值，并非已验证超参数；默认权重为 0 保持原 PPO 路径。
恢复训练仍要求配置一致，不支持通过 `--resume` 将无约束旧实验直接改为新实验。
日志记录已接受优化 minibatch 的 support loss、加权 loss、确定性/采样 OOD 比例及
距离/阈值比值。阈值越界率是参考区域指标，不是失败率或技能使用率。

2026-12-04 本地标定输出：`outputs/planner/slsr_calibration_20261204/`（global）与
`outputs/planner/slsr_per_skill_20261204/`（per_skill）。后者阈值 gait/climb/jump
分别约 0.09679/0.04808/0.05618，验证并集 OOD 约 5.00%/4.77%/4.20%。
这些数据只验证参考库标定；不能证明导航或时序控制改善。需后续独立仿真对照验证。

## 8 / 12 / 16 维对照（2026-12-04）

Planner actor 输出层和 log_std 长度从 AE checkpoint 的 latent_dim 读取；旧 16 维
checkpoint 保持兼容。机器人 action 维数仍为 16，本体观测和 occ 不变。

本次指定三组：GPU0 使用 autoencoder_dim8（不加 SLSR），GPU1 使用
 autoencoder_dim12（不加 SLSR），GPU3 使用 autoencoder（16 维，per_skill SLSR，
weight=0.001）。每组单卡 8192 环境，1000 iter，horizon=24，epochs=4，
batch_size=1024，minibatches=32，learning_rate=0.0001，target_kl=0.03，seed=42。
沿用上一轮 continuous navigation v2 配置及当前 Unitree 物理设置。
三组均从头训练；AE 是现有各自预训练权重，不宣称 AE 训练种子完全一致。
此设计比较三个方案的最终效果，不能独立估计维度和 SLSR 的因果作用。

本地启动配置及一次性队列脚本：`outputs/planner/server_launch_dims_20261204/`。
服务器独立实验根目录：
`/home/xjj/Go2W-Nav/outputs/planner_server/20261204_dims_8_12_16_slsr/`。
等待现有 climb rough→climb 和 jump 完整流程的 finished_at、成功退出码以及
0/1/3 卡各至少 20000 MiB 空闲；先三组完整规模各短测 1 iter，全部成功才启动
正式 1000 iter。现有任务失败或短测失败不会启动正式训练。状态记录 status.json；
各组日志 dim{8,12,16}_{smoke,train}.log；不覆盖现有训练源码和输出。

2026-12-04 空卡短测：单卡 8192 环境需要扩大 PhysX collision stack 和 rigid patch
缓冲区；按环境数统一扩容（三组一致）后无 buffer overflow，三组均完成 1 iter。
8/12 维约 15 秒，16 维 KNN SLSR 约 70 秒；仅为首轮短测，不是稳定速度估计。
服务器 start_free_gpu_v3.py 于 17:12 启动三组正式 1000 iter，检查短测退出码及
buffer overflow 后才启动。早期失败短测输出保留。源码校验见 source_sha256_current.txt。

## 聚类球形支持区域（16 维重启）

`calibrate_clusters.py` 用原 train latent bank 分技能 KMeans（64 个中心/技能，
seed42，n_init10）；validation 环境 ID 交替划分半数标定、半数审计。
局部半径取分配到中心的标定样本距离 Q95；少于20个样本使用该技能共享 Q95
半径。在线用最小 distance/radius 的 hinge square，均值和重参数采样各半，
权重仍为0.001；半径是原始欧氏距离，无 RMS 缩放。AE和参考区域固定。
局部球会近似原 KNN 支持区域，不能宣称等价；审计技能数据判断一致率94.05%，
扰动数据83.73%，插值数据94.67%。技能审计越界率7.61%（KNN5.54%）。
标定输出：outputs/planner/cluster_support_20261204/。
服务器独立 source 和输出：原实验根目录下 cluster16/；保留旧 dim16_train，
新训练从头开始1000iter，不改变8/12维进程。状态查 cluster16/status.json。

## Flow Planner 对照（2026-12-05）

`action_mapping=flow`：Actor 初始均值严格为0，log_std=0，采样无界高斯坐标 w；
`runner.map_latent(w)` 调用冻结 `flow.inverse(w)`（已含反标准化和 tanh），再送冻结 AE。
PPO 保存 w 并在 w 空间计算概率、熵和 KL，不对 w 额外做 tanh。
`latent_support_weight=0`，不使用聚类/KNN loss。旧 direct 模式保持原 tanh 接口。
Flow 与 AE 哈希匹配；Flow 权重与哈希内嵌 checkpoint，回放与恢复不依赖外部文件。
指标包含 w 二阶矩、|w|>3 比例、z 达到浮点边界比例及策略标准差。
饱和点不送回 atanh，未额外裁剪动作。小比例饱和不等同于越出闭区间。

服务器独立源码和输出：`/home/xjj/Go2W-Nav/outputs/planner_server/20261205_flow_v1/`。
三卡0/1/3，总环境8192；10iter短测通过后从头训练1000iter。
Flow使用 `outputs/autoencoder/20261205_flow_v1/training/best.pt`，AE保持匹配的旧16维模型。
正式运行状态查 status.json，日志 train.log，checkpoint 位于 train/rank*/。
截至启动验收三rank均完成21iter、128个optimizer steps/iter，约8.22秒/iter，无数值/显存/物理buffer错误。
这是运行验收，不证明导航性能或闭环技能保留；后续须独立回放并按同一参考库检查KNN距离。

## Flow ±3 坐标实验（2026-12-05）

新增 `flow_bound=3`，完整链路为 raw v -> w=3*tanh(v/3) ->
flow.inverse(w)（逆 coupling、反标准化、tanh 各一次）-> 原AE Decoder。
默认 flow_bound=0 保留旧无界Flow checkpoint行为。PPO存储v，概率比和熵在v空间计算；
固定坐标变换的Jacobian在新旧策略比中抵消。回放和evaluate复用map_latent。
初始v标准差1，对应w二阶矩约0.838，不再是精确标准高斯。

19项测试通过；真实模型逐步计算与接入接口的latent/action误差均为0，检查记录
`outputs/planner/flow_bound3_validation_20261205/report.json`。
服务器目录 `/home/xjj/Go2W-Nav/outputs/planner_server/20261205_flow_bound3/`。
原计划0/1/3三卡、8192总环境、10iter短测后从头1000iter；辅助损失为0。
本次短测因服务器NVML驱动/库版本不匹配导致NCCL失败，Vulkan同时初始化失败，
正式训练尚未启动；需修复服务器驱动环境后以新短测输出目录重新验收。

服务器驱动修复后，±3 Flow 改为四卡0/1/2/3实验，目录
`/home/xjj/Go2W-Nav/outputs/planner_server/20261205_flow_bound3_4gpu/`。
总环境8192，每rank2048；10iter四卡短测通过，所有rank的w越界比例为0，
随后从头启动1000iter。原失败三卡目录保留。其余参数与无界Flow一致。
