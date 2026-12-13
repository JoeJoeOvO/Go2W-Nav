# 训练、续训与回放

在项目根目录、已配置 Isaac Lab 的 Python 环境中执行。每次运行使用一个新的 `--output` 目录，防止覆盖已有结果。默认记录本地 TensorBoard 和 JSONL 指标，不依赖线上日志账号。

## 技能与 Planner 的接触摩擦

Gait、Climb（含 Rough 预训练）、Jump 和 Planner 共用 [`TERRAIN_FRICTION = 0.8`](../src/go2w_nav/common/skill_components/envs/__init__.py)。地形和仿真默认材质的静、动摩擦系数均为 0.8。两种系数分别按 `multiply` 规则合并，即地形系数乘以机器人材质系数。

| 运行方式 | 机器人材质的静、动摩擦系数 | 名义接触摩擦 |
|---|---|---|
| 技能训练（含 Rough 预训练） | 启动时在 [0.50, 1.25] 内采样 | [0.40, 1.00] |
| 技能回放 | 关闭 `physics_material` 随机化，使用默认值 0.8 | 固定为 0.64 |
| Planner 训练、评估和回放 | 启动时在 [0.50, 1.25] 内采样 | [0.40, 1.00] |

材质随机化在环境启动时执行一次，回合重置不会重新采样。关闭技能回放的接触材质随机化时，电机增益和关节摩擦仍按各自配置随机化。

## 本地单卡

```bash
python scripts/train_skill.py --task Go2W-Nav-Gait-v0 --num-envs 4096 --updates 5000 --output outputs/gait/run01 --headless --device cuda:0
python scripts/train_skill.py --task Go2W-Nav-Jump-v0 --num-envs 4096 --updates 6000 --output outputs/jump/run01 --headless --device cuda:0
```

环境数须按显存调整；4096 是原实验的一个规模，不是本机默认保证可运行的规模。姿态版 gait 尚无源仓库训练完成模型；本项目只验证训练链路。

## Jump 平地参考轨迹

Jump 的 GoalGrid 训练库仅保留 26 条平地跳跃轨迹，包含基础库中的 3 条和网格扩展的 23 条。剔除两条沟壑和两条斜坡轨迹后，保留原有平地轨迹的相对采样权重，每 10 个环境仍按 7 个跳跃、3 个轮式移动分配。回放的 27 组目标独立于训练轨迹条数。

原编号 0～2 不变，原编号 7～29 对应当前 3～25。跨版本比较时请按轨迹名称匹配。带有旧 30 条轨迹采样状态的训练检查点不能直接恢复到新库。原始库的来源哈希保留在 `docs/sources.json`，当前平地库的哈希由 `tests/test_reference_bank.py` 核对。

## Climb 的两个阶段

```bash
python scripts/train_skill.py --task Go2W-Nav-Climb-Pretrain-v0 --num-envs 4096 --updates 5000 --output outputs/climb/pretrain01 --headless
python scripts/train_skill.py --task Go2W-Nav-Climb-v0 --pretrain-checkpoint outputs/climb/pretrain01/model_005000.pt --num-envs 4096 --updates 5000 --output outputs/climb/train01 --headless
```

高台阶段加载前置网络和优化器状态；本项目阶段内计数重新从零开始。未迁移旧模型，也不允许误将高台当作默认从零训练。
原实验前置阶段/高台阶段的并行规模需单独设置；改变规模会改变总采样量。这里提供统一的启动示例，不宣称与历史实验采样预算相等。

## 单台服务器多卡

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nnodes=1 --nproc-per-node=4 scripts/train_skill.py --distributed --task Go2W-Nav-Gait-v0 --num-envs 1024 --updates 5000 --output outputs/gait/server01 --headless
```

其他技能使用同一入口；climb 高台阶段仍需要 `--pretrain-checkpoint`。每个进程一张卡，各自运行仿真环境，同步模型、梯度和自适应学习率；指标汇总后仅主进程写入模型和日志。

单卡和多卡都按每次 PPO 更新汇总日志。奖励明细和指令跟踪误差按各步实际结束的回合数加权。没有回合结束时，不重复计入上次重置的回合数据。地形等级、终止原因占比和 Jump 各动作组的平滑成功率取各卡最新值，按环境数加权。Jump 的最大采样权重取各卡最新值中的最大值。

Jump 的 `ground_attempt_count` 和 `ground_success_count` 为本轮所有卡的总次数。`ground_success_rate` 用总成功次数除以总尝试次数，`ground_peak_height` 按尝试次数加权。没有地面起跳尝试时，省略这两项均值。历史日志仍使用旧统计方式。

`--num-envs` 是每卡数量。总环境数为每卡数量乘以进程数；每次更新采样数再乘以 `num_steps_per_env`（当前为 24）。比较单卡与多卡时，要明确是固定总环境数还是固定每卡环境数。
本机仅一张 NVIDIA GPU，真实多卡仿真需要服务器验收；两进程 CPU 通信测试不能替代 GPU 验收。本阶段只支持单服务器，不支持跨服务器训练。

## 续训与回放

```bash
python scripts/train_skill.py --task Go2W-Nav-Gait-v0 --checkpoint outputs/gait/run01/model_005000.pt --num-envs 1024 --updates 1000 --output outputs/gait/resume01 --headless
python scripts/archive/play.py --task Go2W-Nav-Gait-v0 --checkpoint outputs/gait/run01/model_005000.pt --num-envs 4 --steps 1000 --headless
```

`--updates` 始终表示本次额外更新次数，不是累计目标。checkpoint 的数字表示已经完成的更新次数，与原仓库从零开始的迭代标签不同。
`--checkpoint` 只能恢复同任务；`--pretrain-checkpoint` 只能把 Climb-Pretrain 转给 Climb。模型中不保存 GPU 数量绑定，支持改变训练卡数；真实跨卡数续训仍待服务器验收。
同任务续训时，PPO 从检查点中 Adam 保存的实际学习率继续自适应调整。Climb 从 Rough 转入高台混训时，保留 Adam 动量和内部步数，PPO 从新阶段配置的学习率开始，并在首次 KL 调整时将结果写回优化器。

三个技能都按每轮实际训练规模累加 `total_samples`，每个环境走一步计一个样本。同任务续训会接着检查点的计数累加，改变卡数或每卡环境数只影响新增样本。Climb 从 Rough 转入高台混训时从零单独计数。
旧检查点缺少计数时，训练器会核对同目录的 `run.json`。如果能确认该阶段从头启动，便按原环境总数、原采样步数和已完成轮数还原。若记录缺失、配置不符或该次运行本身是同任务续训，则发出警告，从本次续训开始统计。后续检查点和日志持续标记 `total_samples_complete=false`，此时不能把该数值当作整个阶段的样本总量。

Climb 的 Rough 预训练和高台混训均在检查点中按训练进程保存地形等级和地形列。使用 `--checkpoint` 且卡数和每卡环境数相同时，每个环境在原等级和对应列上开始新回合。改变训练规模时，保留新环境的地形列分配，按地形类型汇总原有等级，按分位数重新分配。旧检查点或缺少历史样本的地形类型沿用初始等级并发出提示。使用 `--pretrain-checkpoint` 从 Rough 转入混训时，高台课程按新阶段配置初始化。
续训会重建仿真环境，当前回合的物理状态和随机数状态未保存，因此不保证与未中断运行逐步一致。

## 最小短测

将环境数降至 4、更新数降至 1，并使用 `outputs/smoke/<独立目录>`；climb 先生成短测预训练 checkpoint 再测试高台加载。短测只检查链路，不证明技能性能。

```bash
python -m pytest -q --basetemp=outputs/test_tmp_new -o cache_dir=outputs/pytest_cache_new
```

使用新的测试临时目录，避免 pytest 自动清理先前产物。运行后先审阅结果，再由用户决定清理。

## 技能回放

三个脚本分别实现自己的回放循环，不转发到 `play.py`；不需要 `--task`。默认单环境、有界面时按实时播放。

```bash
python scripts/play_gait.py --checkpoint outputs/gait/run01/model_005000.pt --device cuda:0
python scripts/play_climb.py --checkpoint outputs/climb/train01/model_005000.pt --device cuda:0
python scripts/play_jump.py --checkpoint outputs/jump/run01/model_006000.pt --device cuda:0
```

- gait：默认显示右侧手动指令面板。先选择 rolling/trot/bound，再输入 vx、vy、yaw rate、height、pitch、roll、frequency 和 clearance；点击 Confirm 后无 reset 地发送。加 `--sweep` 可按当前训练配置动态生成自动遍历案例，`--combinations` 额外加入组合指令。
- climb：遍历 0.5/0.6/0.7/0.8/0.9/1.0 m/s，横向速度为零，保留训练中的世界航向 0 反馈控制。每个案例默认 30 秒，并重置到六平台场景起点。平台高度是场景参数，不是该技能的 cmd。
- jump：默认遍历距离 0.3/0.65/1.0 m × 横向 −0.25/0/0.25 m × 高度 0.1/0.2/0.3 m，共 27 组，速度保持 1 m/s。距离相对起跳线；每个回合结束后切换目标，保留相机、标记和结果面板。`--steps` 可限制总步数。

三个脚本均支持 `--cycles`、`--ae`、`--record-latents` 和 `--headless`；Gait 的 `--cycles` 和 `--seconds` 用于 `--sweep` 模式，Climb 使用 `--seconds` 调整案例时长。无界面 Gait 自动采用 sweep，应指定有限 `--cycles`（Jump 也可限制 `--steps`）。

`play.py` 保留为通用回放工具，不是这三个遍历入口的依赖。jump 的标记与相机仍复用任务中的可视化组件，不复制进脚本。
