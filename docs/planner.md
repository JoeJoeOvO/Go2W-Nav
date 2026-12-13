# Latent Planner PPO

当前模块为 `src/go2w_nav/multi_terrain_nav/`。使用当前 `GO2W_CFG` 的全部 UnitreeActuatorCfg，保留自碰撞、力矩速度包络、armature、摩擦、1–4 步延迟、reset 延迟对齐，以及启动时的关节摩擦和电机增益随机化。训练和评估使用同一物理配置。没有修改 skill 的奖励或训练入口。

Planner 的九类地形均使用 0.8 的静、动摩擦系数。训练、评估和回放共用同一套环境配置，机器人材质的静、动摩擦系数在启动时从 [0.50, 1.25] 内采样，回合重置时不重新采样。即使回放单台机器人，名义接触摩擦也仍在 [0.40, 1.00] 范围内。技能回放则固定为 0.64，详见[接触摩擦配置](training.md#技能与-planner-的接触摩擦)。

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
