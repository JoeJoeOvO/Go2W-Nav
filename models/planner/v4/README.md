# Go2W Planner V4 (`gait3` 4-Skill · Vanilla PPO + General Leg-Power Reward)

本目录提供两套满程 `1000` 轮的 **16 地形共享四技能 Planner** 最终检查点、逐地形训练日志、[来源清单](manifest.json) 与 **16 段 `test` 留出集单局实跑视频**：

| 目录 | 说明 | 16 地形平均胜率 |
| :--- | :--- | :---: |
| [`mixed4096/`](mixed4096/) | **标准零探索补丁原生 PPO 版**：使用与主线 V3 完全一致的原生 Hybrid PPO 优化器（`L0` 起始课程、纯 Softmax 路由、零探索启发式补丁）与全 16 地形统一 12 腿正机械功率奖励（`power = 0.20`，零逐地形特调），`2 × 8192 = 16,384` 环境，`global_batch_size = 4096`。 | **`95.85%`** |
| [`variants/pcdr_delay03/mixed4096/`](variants/pcdr_delay03/mixed4096/) | **实机感知硬化版（`--pointcloud-dr --vision-delay 0 3`）**：从头开启 Orin + Mid-360 标定点云测距噪声（`5–15 mm`）、`5%–20%` 随机丢点、`1.5 cm / 2°` 外参抖动、AR(1) 里程计漂移以及 **`0–60 ms`（`0–3` 步）随机扫描交付延迟**（激活 4 维 `scan_delta` 补偿），`4 × 4096 = 16,384` 环境，`global_batch_size = 4096`。 | **`95.21%`** |

- **底层冻结技能（4 技能 `skill_set: gait3`）**：[Rolling 1400](../../skills/rolling/)、[Trot 1600](../../skills/trot/)、[Bound 1600](../../skills/bound/)、[Climb 5000](../../skills/climb/)。
- **零逐地形奖励特调**：全 16 个地形完全共用 [`configs/planner/base.yaml`](../../../configs/planner/base.yaml) 的同一套纯物理奖励（详见 [`mixed4096/terrain_rewards.json`](mixed4096/terrain_rewards.json)）。

## 快速加载与回放

在仓库根目录执行以下命令（加 `--check` 可在纯 CPU 下校验权重签名与 16 地形路由）：

```bash
# 纯 CPU 校验原生 PPO 主模型与实机感知硬化变体
python scripts/planner/play_planner.py --mixed 4096 --terrain flat --iteration 1000 --check
python scripts/planner/play_planner.py --root models/planner/v4/variants/pcdr_delay03 --mixed 4096 --terrain gap --iteration 1000 --check

# 启动 Isaac Lab 交互回放面板（--mixed 4096 默认自动定位至 models/planner/v4）
python scripts/planner/play_planner.py --mixed 4096 --terrain gap --iteration 1000
python scripts/planner/play_planner.py --root models/planner/v4/variants/pcdr_delay03 --mixed 4096 --terrain stepping_stones --iteration 1000
```

## 一、原生 PPO 主模型 10 段 `test` 留出集实跑视频（[`videos/`](videos/)）

确定性 `mean` 模式（`seed = 1042`）下录制，**10 / 10 首局（`episode = 0`）一次性通关**（元数据与 SHA-256 见 [`videos/episodes_summary.json`](videos/episodes_summary.json)）：

| 地形 (`test` 留出集) | 结果 / 耗时 | 回报 | 切换 | 完整 10 Hz 技能分段时序 | 视频文件 |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **`flat L5`** (`N5` 随机大偏航) | **WIN** (`5.22 s`) | `+23.87` | `1` | `trot(0.0–0.8s)` → **`rolling(0.8–5.2s)`**（`85%` 纯 `Rolling`） | [`videos/flat_L5.mp4`](videos/flat_L5.mp4) |
| **`flat L5`** (`N0` 笔直对照) | **WIN** (`4.98 s`) | `+23.79` | `1` | `trot(0.0–0.3s)` → **`rolling(0.3–4.9s)`**（`94%` 纯 `Rolling`） | [`videos/flat_L5_N0.mp4`](videos/flat_L5_N0.mp4) |
| **`double_bridge L5`** (`14 cm`) | **WIN** (`3.38 s`) | `+21.83` | `0` | **`rolling(0.0–3.3s)`**（全程 `100%` 纯 `Rolling`） | [`videos/double_bridge_L5.mp4`](videos/double_bridge_L5.mp4) |
| **`low_pass L5`** (`35 cm`) | **WIN** (`4.04 s`) | `+27.91` | `1` | `trot(0.0–0.3s)` → **`rolling(0.3–4.0s)`**（`93%` 纯 `Rolling`） | [`videos/low_pass_L5.mp4`](videos/low_pass_L5.mp4) |
| **`gap L5`** (`50 cm` 宽沟) | **WIN** (`4.00 s`) | `+22.32` | `3` | `trot(0.0–0.3s)` → `rolling(0.3–1.9s)` → **`bound(1.9–2.5s)`** → `rolling(2.5–4.0s)` | [`videos/gap_L5.mp4`](videos/gap_L5.mp4) |
| **`slanted_landing L5`** | **WIN** (`4.88 s`) | `+27.75` | `5` | `trot(0.0–0.6s)` → `rolling(0.6–1.8s)` → **`bound(1.8–2.4s)`** → `rolling(2.4–2.8s)` → **`bound(2.8–3.4s)`** → `rolling(3.4–4.8s)` | [`videos/slanted_landing_L5.mp4`](videos/slanted_landing_L5.mp4) |
| **`stepping_stones L4`** | **WIN** (`8.16 s`) | `+41.73` | `7` | `trot(0.0–0.3s)` → `rolling(0.3–1.9s)` → **3 × `[bound → rolling]`** (`1.9–8.1s`) | [`videos/stepping_stones_L4.mp4`](videos/stepping_stones_L4.mp4) |
| `high_platform L5` (`80 cm`) | **WIN** (`5.40 s`) | `+26.48` | `4` | `trot(0.0–1.2s)` → `climb(1.2–2.8s)` → `rolling(2.8–4.0s)` → `climb(4.0–4.4s)` → `rolling(4.4–5.4s)` | [`videos/high_platform_L5.mp4`](videos/high_platform_L5.mp4) |
| `boulder L5` (`65 cm`) | **WIN** (`5.60 s`) | `+27.05` | `4` | `trot(0.0–1.2s)` → `climb(1.2–3.2s)` → `rolling(3.2–4.0s)` → `climb(4.0–4.4s)` → `rolling(4.4–5.6s)` | [`videos/boulder_L5.mp4`](videos/boulder_L5.mp4) |
| `obstacle_field L5` | **WIN** (`6.12 s`) | `+23.65` | `5` | `trot` 穿林绕柱 + 直道自动切 `rolling(3.5–6.1s)` 冲线 | [`videos/obstacle_field_L5.mp4`](videos/obstacle_field_L5.mp4) |

## 二、实机感知硬化版 6 段在线扰动+延迟实跑视频（[`pcdr_videos/`](pcdr_videos/)）

在线开启 `pointcloud_dr = True` 与 `vision_delay = [0, 3]`（`0–60 ms` 随机延迟）录制，**6 / 6 首局一次性通关**（元数据见 [`pcdr_videos/episodes_summary.json`](pcdr_videos/episodes_summary.json)）：

| 地形 (`test` + 在线点云扰动延迟) | 结果 / 耗时 | 回报 | 完整 10 Hz 技能分段时序 | 视频文件 |
| :--- | :---: | :---: | :--- | :--- |
| **`stepping_stones L4`** | **WIN** (`6.66 s`) | `+41.49` | `trot(0.0–0.6s)` → `rolling(0.6–1.4s)` → **`bound(1.4–6.1s)`** → `rolling(6.1–6.6s)` | [`pcdr_videos/stepping_stones_L4.mp4`](pcdr_videos/stepping_stones_L4.mp4) |
| **`slanted_landing L5`** | **WIN** (`4.42 s`) | `+26.80` | `trot(0.0–1.0s)` → `rolling(1.0–1.8s)` → **`bound(1.8–2.3s)`** → `rolling(2.3–3.1s)` → **`bound(3.1–3.7s)`** → `rolling(3.7–4.4s)` | [`pcdr_videos/slanted_landing_L5.mp4`](pcdr_videos/slanted_landing_L5.mp4) |
| **`gap L5`** (`50 cm` 宽沟) | **WIN** (`3.44 s`) | `+21.45` | `trot(0.0–0.9s)` → `climb(0.9–1.7s)` → `rolling(1.7–2.1s)` → **`bound(2.1–2.7s)`** → `rolling(2.7–3.4s)` | [`pcdr_videos/gap_L5.mp4`](pcdr_videos/gap_L5.mp4) |
| `high_platform L5` (`80 cm`) | **WIN** (`5.76 s`) | `+25.96` | `trot(0.0–1.1s)` → `climb(1.1–3.1s)` → `rolling(3.1–3.9s)` → `climb(3.9–4.7s)` → `rolling(4.7–5.7s)` | [`pcdr_videos/high_platform_L5.mp4`](pcdr_videos/high_platform_L5.mp4) |
| `obstacle_field L5` | **WIN** (`6.06 s`) | `+23.72` | `trot(0.0–5.2s)` → `rolling(5.2–6.0s)` | [`pcdr_videos/obstacle_field_L5.mp4`](pcdr_videos/obstacle_field_L5.mp4) |
| `double_bridge L5` (`14 cm`) | **WIN** (`4.26 s`) | `+21.75` | `climb(0.0–4.2s)`（利用限速 `1.5 m/s` 四轮稳态跟踪抵御 `60 ms` 盲区延迟） | [`pcdr_videos/double_bridge_L5.mp4`](pcdr_videos/double_bridge_L5.mp4) |

## 三、第 981–1000 轮全 16 地形训练指标与技能占比（原生 PPO 主模型 `mixed4096`）

| 地形 | 胜率 | `L5` 环境占比 | `Rolling` | `Trot` | `Bound` | `Climb` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `double_bridge` | `98.9%` | `100.0%` | **`99.1%`** | `0.1%` | `0.0%` | `0.8%` |
| `flat` | `99.9%` | `100.0%` | **`90.1%`** | `9.9%` | `0.0%` | `0.0%` |
| `low_pass` | `100.0%` | `100.0%` | **`88.9%`** | `11.1%` | `0.0%` | `0.0%` |
| `random_rough` | `100.0%` | `100.0%` | **`87.9%`** | `12.0%` | `0.0%` | `0.1%` |
| `pyramid_stairs` (`stairs_down`) | `99.8%` | `100.0%` | **`67.6%`** | `13.4%` | `0.0%` | `19.0%` |
| `hf_pyramid_slope` (`slope_down`) | `99.7%` | `100.0%` | **`63.9%`** | `13.5%` | `0.0%` | `22.6%` |
| `gap` | `98.7%` | `100.0%` | **`60.8%`** | `12.7%` | **`22.3%`** | `4.2%` |
| `obstacle_field` | `96.9%` | `100.0%` | **`56.3%`** | **`43.2%`** | `0.0%` | `0.5%` |
| `slanted_landing` | `98.2%` | `100.0%` | **`54.6%`** | `13.6%` | **`27.6%`** | `4.1%` |
| `bar` | `99.8%` | `100.0%` | `41.8%` | `16.7%` | `0.0%` | `41.4%` |
| `boxes` | `99.6%` | `100.0%` | `39.2%` | `25.6%` | `0.0%` | `35.3%` |
| `stepping_stones` | `49.3%` | `16.7%` | `35.3%` | `8.9%` | **`55.1%`** | `0.8%` |
| `pyramid_stairs_inv` (`stairs_up`) | `99.9%` | `100.0%` | `34.7%` | `13.8%` | `0.0%` | **`51.5%`** |
| `high_platform` | `97.6%` | `100.0%` | `31.5%` | `21.8%` | `0.6%` | **`46.1%`** |
| `boulder` | `98.5%` | `100.0%` | `29.5%` | `21.3%` | `1.1%` | **`48.2%`** |
| `hf_pyramid_slope_inv` (`slope_up`) | `97.0%` | `98.6%` | `24.3%` | `31.0%` | `0.0%` | **`44.7%`** |
