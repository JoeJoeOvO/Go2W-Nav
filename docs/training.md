# 训练、续训与回放

在项目根目录、已配置 Isaac Lab 的 Python 环境中执行。每次运行使用一个新的 `--output` 目录，防止覆盖已有结果。默认记录本地 TensorBoard 和 JSONL 指标，不依赖线上日志账号。

## 本地单卡

```bash
python scripts/train.py --task Go2W-Nav-Gait-v0 --num-envs 4096 --updates 5000 --output outputs/gait/run01 --headless --device cuda:0
python scripts/train.py --task Go2W-Nav-Jump-v0 --num-envs 4096 --updates 5000 --output outputs/jump/run01 --headless --device cuda:0
```

环境数须按显存调整；4096 是原实验的一个规模，不是本机默认保证可运行的规模。姿态版 gait 尚无源仓库训练完成模型；本项目只验证训练链路。

## Climb 的两个阶段

```bash
python scripts/train.py --task Go2W-Nav-Climb-Pretrain-v0 --num-envs 4096 --updates 5000 --output outputs/climb/pretrain01 --headless
python scripts/train.py --task Go2W-Nav-Climb-v0 --pretrain-checkpoint outputs/climb/pretrain01/model_005000.pt --num-envs 4096 --updates 5000 --output outputs/climb/train01 --headless
```

高台阶段加载前置网络和优化器状态；本项目阶段内计数重新从零开始。未迁移旧模型，也不允许误将高台当作默认从零训练。
原实验前置阶段/高台阶段的并行规模需单独设置；改变规模会改变总采样量。这里提供统一的启动示例，不宣称与历史实验采样预算相等。

## 单台服务器多卡

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nnodes=1 --nproc-per-node=4 scripts/train.py --distributed --task Go2W-Nav-Gait-v0 --num-envs 1024 --updates 5000 --output outputs/gait/server01 --headless
```

其他技能使用同一入口；climb 高台阶段仍需要 `--pretrain-checkpoint`。每个进程一张卡，各自运行仿真环境，同步模型、梯度和自适应学习率；指标汇总后仅主进程写入模型和日志。

`--num-envs` 是每卡数量。总环境数为每卡数量乘以进程数；每次更新采样数再乘以 `num_steps_per_env`（当前为 24）。比较单卡与多卡时，要明确是固定总环境数还是固定每卡环境数。
本机仅一张 NVIDIA GPU，真实多卡仿真需要服务器验收；两进程 CPU 通信测试不能替代 GPU 验收。本阶段只支持单服务器，不支持跨服务器训练。

## 续训与回放

```bash
python scripts/train.py --task Go2W-Nav-Gait-v0 --checkpoint outputs/gait/run01/model_005000.pt --num-envs 1024 --updates 1000 --output outputs/gait/resume01 --headless
python scripts/play.py --task Go2W-Nav-Gait-v0 --checkpoint outputs/gait/run01/model_005000.pt --num-envs 4 --steps 1000 --headless
```

`--updates` 始终表示本次额外更新次数，不是累计目标。checkpoint 的数字表示已经完成的更新次数，与原仓库从零开始的迭代标签不同。
`--checkpoint` 只能恢复同任务；`--pretrain-checkpoint` 只能把 Climb-Pretrain 转给 Climb。模型中不保存 GPU 数量绑定，支持改变训练卡数；真实跨卡数续训仍待服务器验收。
保留源运行器的学习率恢复行为：加载优化器状态，自适应 PPO 的内部学习率从任务配置开始，并在首次 KL 更新时写回优化器。没有引入新的 warm-start 规则。
恢复会重建仿真环境，未保存环境状态与随机数状态，因此不保证与未中断运行逐步一致。

## 最小短测

将环境数降至 4、更新数降至 1，并使用 `outputs/smoke/<独立目录>`；climb 先生成短测预训练 checkpoint 再测试高台加载。短测只检查链路，不证明技能性能。

```bash
python -m pytest -q --basetemp=outputs/test_tmp_new -o cache_dir=outputs/pytest_cache_new
```

使用新的测试临时目录，避免 pytest 自动清理先前产物。运行后先审阅结果，再由用户决定清理。
