# Go2W Planner V4 (`gait3` 4-Skill · General Leg-Power Reward)

本目录归档 **16 地形共享四技能 Planner（`mixed16_16384_gait3_v4_legpower`）** 第 1000 轮最终检查点、逐地形训练日志、[来源清单](manifest.json) 与 **10 段 `test` 留出集单局实跑视频**。

- **底层冻结技能（4 技能 `skill_set: gait3`）**：[Rolling 1400](../../skills/rolling/)、[Trot 1600](../../skills/trot/)、[Bound 1600](../../skills/bound/)、[Climb 5000](../../skills/climb/)。
- **训练规模**：`4 × 4096 = 16,384` 并行环境（每地形全局 `1,024` 环境），`global_batch_size = 4096`（每卡 `batch_size = 1024`），满程 `1000` 轮（`1,948,044,005` 物理控制步）。
- **零逐地形奖励特调**：全 16 个地形完全共用同一套纯物理奖励（详见 [`mixed4096/terrain_rewards.json`](mixed4096/terrain_rewards.json)），仅统计 **12 个腿部关节电机的正机械功率**（`power = 0.20`，轮毂驱动力矩保留在 `load = 0.10`），配合精确轮心扫掠深坑终止与坑壁爬墙终止，彻底消除了 V3 Mixed 的步态坍缩与掉轮爬沟捷径。
- **整体表现**：16 地形训练末期平均胜率 **`95.61%`**，**15 / 16 个地形满难度 `L5` 胜率达 `95.2%–100.0%`**，并在不给任何技能标签奖励的前提下自然涌现出清晰的四技能地形分工。

## 快速加载与回放

在仓库根目录执行以下命令（加 `--check` 可在纯 CPU 下校验权重签名与 16 地形路由）：

```bash
# 纯 CPU 校验 V4 权重与配置
python scripts/planner/play_planner.py --root models/planner/v4 --mixed 4096 --terrain gap --iteration 1000 --check

# 启动 Isaac Lab 交互回放面板（或直接省略 --root，--mixed 4096 自动定位至 models/planner/v4）
python scripts/planner/play_planner.py --mixed 4096 --terrain gap --iteration 1000

# 在 test 留出集录制单地形回放视频
python scripts/planner/play_planner.py --headless --enable_cameras \
  --root models/planner/v4 --mixed 4096 --terrain gap --iteration 1000 \
  --split test --level 5 --nav-level 5 --eval-steps 300 --video \
  --output outputs/planner/v4_gap_test
```

## 10 段 `test` 留出集单局实跑视频（[`videos/`](videos/)）

确定性 `mean` 模式下录制，10/10 首局一次性通关（详细元数据与 SHA-256 见 [`videos/episodes_summary.json`](videos/episodes_summary.json)）：

| 地形 (`test` 留出集) | 结果 / 耗时 | 回报 | 切换 | 完整 10 Hz 技能分段时序 | 视频文件 |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **`gap L5`** (`50 cm` 宽沟) | **WIN** (`4.20 s`) | `+22.24` | `3` | `trot(0.0–0.7s)` → `rolling(0.7–1.9s)` → **`bound(1.9–2.5s)`** → `rolling(2.5–4.2s)` | [`videos/gap_L5.mp4`](videos/gap_L5.mp4) |
| **`slanted_landing L5`** | **WIN** (`5.78 s`) | `+27.66` | `5` | `trot(0.0–0.3s)` → `rolling(0.3–2.3s)` → **`bound(2.3–2.9s)`** → `rolling(2.9–3.7s)` → **`bound(3.7–4.3s)`** → `rolling(4.3–5.8s)` | [`videos/slanted_landing_L5.mp4`](videos/slanted_landing_L5.mp4) |
| **`stepping_stones L4`** | **WIN** (`7.68 s`) | `+42.31` | `11` | `trot(0.0–0.3s)` → `rolling(0.3–1.9s)` → **5 × `[bound(0.6s) → rolling(0.4s)]`** (`1.9–6.5s`) → `rolling(6.5–7.7s)` | [`videos/stepping_stones_L4.mp4`](videos/stepping_stones_L4.mp4) |
| **`double_bridge L5`** (`14 cm`) | **WIN** (`3.54 s`) | `+21.74` | `0` | **`rolling(0.0–3.6s)`**（全程 `100%` 纯 `Rolling`） | [`videos/double_bridge_L5.mp4`](videos/double_bridge_L5.mp4) |
| **`low_pass L5`** (`35 cm`) | **WIN** (`4.20 s`) | `+27.86` | `1` | `trot(0.0–0.3s)` → **`rolling(0.3–4.2s)`**（`93%` 纯 `Rolling`） | [`videos/low_pass_L5.mp4`](videos/low_pass_L5.mp4) |
| `high_platform L5` (`80 cm`) | **WIN** (`5.86 s`) | `+26.51` | `4` | `trot(0.0–1.1s)` → `climb(1.1–3.1s)` → `rolling(3.1–3.9s)` → `climb(3.9–4.7s)` → `rolling(4.7–5.9s)` | [`videos/high_platform_L5.mp4`](videos/high_platform_L5.mp4) |
| `boulder L5` (`65 cm`) | **WIN** (`5.32 s`) | `+27.15` | `4` | `trot(0.0–1.1s)` → `climb(1.1–3.1s)` → `rolling(3.1–3.9s)` → `climb(3.9–4.3s)` → `rolling(4.3–5.4s)` | [`videos/boulder_L5.mp4`](videos/boulder_L5.mp4) |
| `obstacle_field L5` | **WIN** (`5.90 s`) | `+23.58` | `1` | `trot(0.0–5.0s)` → `rolling(5.0–5.9s)` | [`videos/obstacle_field_L5.mp4`](videos/obstacle_field_L5.mp4) |
| `flat L5` (`N5` 随机偏航) | **WIN** (`5.00 s`) | `+23.46` | `1` | `trot(0.0–3.7s)` → `rolling(3.7–5.0s)` | [`videos/flat_L5.mp4`](videos/flat_L5.mp4) |
| `flat L5` (`N0` 笔直对照) | **WIN** (`4.78 s`) | `+23.26` | `1` | `trot(0.0–3.8s)` → `rolling(3.8–4.8s)` | [`videos/flat_L5_N0.mp4`](videos/flat_L5_N0.mp4) |

## 第 981–1000 轮全 16 地形训练指标与技能占比

| 地形 | 综合胜率 | `L5` 胜率 (`L5` 占比) | `Rolling` | `Trot` | `Bound` | `Climb` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `double_bridge` | `97.9%` | **`98.0%`** (`100%`) | **`98.2%`** | `0.8%` | `0.4%` | `0.6%` |
| `low_pass` | `100.0%` | **`100.0%`** (`100%`) | **`87.5%`** | `10.9%` | `0.7%` | `1.0%` |
| `slanted_landing` | `94.7%` | **`95.2%`** (`100%`) | **`61.4%`** | `12.1%` | **`24.7%`** | `1.9%` |
| `gap` | `97.3%` | **`97.4%`** (`100%`) | **`58.9%`** | `20.8%` | **`18.8%`** | `1.5%` |
| `hf_pyramid_slope` (`slope_down`) | `99.6%` | **`100.0%`** (`100%`) | **`58.9%`** | `39.7%` | `0.7%` | `0.7%` |
| `pyramid_stairs` (`stairs_down`) | `99.1%` | **`99.0%`** (`100%`) | **`58.8%`** | `36.3%` | `0.9%` | `4.0%` |
| `stepping_stones` | `38.6%` | `L4: 51.1%` (`L5: 9.4%`) | **`50.1%`** | `5.3%` | **`40.9%`** | `3.8%` |
| `random_rough` | `99.8%` | **`99.8%`** (`100%`) | **`37.1%`** | `60.6%` | `1.0%` | `1.4%` |
| `hf_pyramid_slope_inv` (`slope_up`) | `99.6%` | **`99.6%`** (`100%`) | `28.0%` | **`69.9%`** | `1.2%` | `0.9%` |
| `boulder` | `98.8%` | **`98.9%`** (`100%`) | `26.1%` | `35.0%` | `0.7%` | **`38.2%`** |
| `boxes` (`discrete_obstacles`) | `99.6%` | **`99.7%`** (`100%`) | `25.4%` | **`69.2%`** | `0.9%` | `4.6%` |
| `flat` | `100.0%` | **`100.0%`** (`100%`) | `24.2%` | **`74.4%`** | `0.9%` | `0.5%` |
| `high_platform` | `98.9%` | **`99.3%`** (`100%`) | `22.2%` | `34.1%` | `0.8%` | **`43.0%`** |
| `bar` (`gates`) | `99.6%` | **`99.7%`** (`100%`) | `20.3%` | **`77.1%`** | `0.9%` | `1.7%` |
| `pyramid_stairs_inv` (`stairs_up`) | `97.9%` | **`98.4%`** (`100%`) | `19.1%` | **`44.9%`** | `0.9%` | **`35.1%`** |
| `obstacle_field` | `98.4%` | **`98.3%`** (`100%`) | `15.4%` | **`82.5%`** | `1.0%` | `1.2%` |
