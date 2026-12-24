# 部署模型接口

[使用与复现](../README.md) · [检查点门槛](contract.py) · [主线执行器](../../src/go2w_nav/planner/skill_interface/executor.py) · [主线感知](../../src/go2w_nav/perception)

## 版本和换模

默认使用 **V3 双技能接口**，兼容 **V4 四技能接口**（导出时传入 `--abi v4`）。技能网络均按仓库 loader 校验 SHA-256、任务、轮次、结构（Actor 隐层 512/256/128，ELU，无 Actor 观测归一化）。

### V3 默认 ABI（`go2w-gait-climb-v3/10hz/67+3/12-3`）

技能顺序为 `Gait`、`Climb`。指定单个检查点时，包内固定为 `gait`、`climb`、`planner`，通过 `selection` 绑定所选 Planner 和配置摘要。未指定检查点的 V3 发布包仍含下表四个模型，默认选 `mixed`。

| Skill / Planner | 固定 SHA-256 |
|---|---|
| `gait` | `0ff5cf75f9be19ec9dac915614893b40274d3635aacbbe2deb6b7971f297b4e1` |
| `climb` | `2dda2b0773dd8e64aad4bddd47dadd2e948b4a1692d129c4848aba99b6ac833b` |
| `flat` | `5cb2b714a3dfe3a87f638fdd9d60cf76aac10503c820b65d1f2a7d10e837643e` |
| `mixed` | `fcdfc4a783a9cdffe427ef2208063137fb6f7a6c68be4eb6c40125fa059b5e68` |

- 模型交接保留代码提交、训练配置、训练轮次、任务或 Mixed16 全部地形配置、Planner 文件 SHA-256、两份冻结技能及来源、坐标/关节映射版本和独立标定记录。运行摘要返回文件哈希和按排序紧凑 JSON 编码的配置哈希，配置范围为 config、可选 terrain_configs 和 ppo。代码提交和设备标定由交接记录另行绑定。
- 部署配置要求 scan_delta=true、categorical_gait=false、legacy_skill_commands=false、rolling_hold=0.4、climb_vx_max=1.5、pointcloud_dr=false、延迟上下限均为 −1（按默认关闭解析为零）、navigation_version 为 2（依次观察导航点）或 3（只观察终点），时间间隔 0.005/0.02/0.1 s。Mixed16 另核对 16 个 profile。缺失 climb_vx_max 的旧配置会被拒绝。

只从可信项目清单加载经过摘要校验的权重。换模步骤见 [模型部署](README.md)。

### V4 可选 ABI（`go2w-gait3-climb-v4/10hz/65+3/6-6-6-3`）

技能顺序为 `Rolling`、`Trot`、`Bound`、`Climb`（命令头维度 `6 / 6 / 6 / 3`，Actor 输入维度 `56 / 58 / 58 / 53`，高层本体 `65` 维 + 目标 `3` 维 + `scan_delta` `4` 维），完整部署包固定包含 6 个模型：

| 模型 | 类型 | 固定 SHA-256 |
|---|---|---|
| `rolling` | Skill (`obs: 56 -> action: 16`) | `464eb04fa9f580d80954f88e78b1eefb816c74b2dd4e395412002373db4cb617` |
| `trot` | Skill (`obs: 58 -> action: 16`) | `52b9c8dedb1644c1ff0905d36815d480363f62fbc48c27161740b3307ce7a40c` |
| `bound` | Skill (`obs: 58 -> action: 16`) | `7355905cf86afe695ace7f5d2cbaf7247456ee5353223e620b19c5f38d849d95` |
| `climb` | Skill (`obs: 53 -> action: 16`) | `2dda2b0773dd8e64aad4bddd47dadd2e948b4a1692d129c4848aba99b6ac833b` |
| `mixed` | Planner (`pointcloud_dr=false`) | `a0f77e348cf335a7cc9b876909a6e76aba7fffad76d82ec435b883251b434cc8` |
| `pcdr_mixed` | Planner (`pointcloud_dr=true`, `0-60 ms` 扫描延迟硬化) | `56becdc62461f0e7ff31889e6067cb7ba60a8ffcb055a8fd70741490e7193885` |

## 坐标和时序

扫描与捕获位姿配对。机身采用前左上坐标系，四元数为 wxyz。机载端按 [frames.py](../perception/frames.py) 检查相邻扫描、姿态及到达时间，并估计当前位姿。该估计不能替代传感器时间同步。

- [观测代码](../../src/go2w_nav/tasks/observations.py)的目标为 Rz(−yaw(t))·(goal_W−p_WB(t))，单位 m，保留目标支撑面相对高度。位姿差为 Rz(−yaw(tₛ))·(p_WB(t)−p_WB(tₛ)) 和包裹到 ±π 的 yaw(t)−yaw(tₛ)，四项分别再限至 ±2。取最后已交付扫描的采集位姿。
- 网络 OCC 输入按 C、Z、Y、X 排列，维度为 2×18×32×48。[打包](../control/controller.py)将网格值 ≥2 转为占据通道，≥1 转为已知通道。Planner 每 100 ms 计算一次，技能每 20 ms 更新一次。

## 观测和命令


[NumPy 组装函数](observations.py)不依赖 ROS 或 PyTorch。调用方须先核对 SDK 槽位和单位、IMU 安装方向及时间一致性。只接受前 16 个候选槽位，设备的其他槽位不进入网络。角速度和投影重力在机身系，目标与位姿差使用统一世界系下的当前及扫描位姿。Planner 在选择技能前取执行器快照，Skill 在选择命令并更新速度平滑后取快照。两者都使用上一拍动作。组装函数不执行切换、保持、限幅、调度或下发，不独立推断执行器状态。

本体下标从 0 起，表内范围包含两端，代码切片左闭右开。
- **previous_action 监督干预约定**：未触发启动渐变、驻车混合与物理限位投影时，`previous` 逐位保留技能 Actor 的原始 `float32` 输出；一旦启动渐变、驻车站姿混合或目标限位投影介入，`previous` 写入实际下发给执行器对应的等效归一化动作（例如完全站稳帧写入全零）。
- **V4 本体（65 维，严格对应 [`observations.py:features_v4`](observations.py) 拼接顺序）**：
  - `0–49`：与下表公共本体一致（`0–2` B 系角速度 `×0.2`、`3–5` 投影重力、`6–17` 腿角偏差、`18–33` 16 关节角速度 `×0.05`、`34–49` 上一底层步实际下发的 16 维动作）。
  - `50–53`：`Rolling / Trot / Bound / Climb` 四技能独热码 `FLAGS4[skill]`。
  - `54–55`：周期步态（`Trot`、`Bound`）相位正弦与余弦 `[sin(2πφ), cos(2πφ)]`；非周期技能（`Rolling`、`Climb`）恒为 `[0, 0]`。
  - `56`：当前剩余保持秒数（`Rolling`）或剩余周期数（`Trot`、`Bound`），`remaining`。
  - `57–62`：当前解码的 6 维技能命令 `cmd[:6]`（`Climb` 仅前 3 项 `[vx_target, 0, wz]` 有效，后 3 项为零）。
  - `63`：前向速度斜坡状态 `vx_slew`（每 50 Hz 拍最多向 `cmd[0]` 变化 `±0.04 m/s`，`Climb` Actor 实际采用的前向速度命令）。
  - `64`：预留 `busy = 0.0`。
- **V3 本体（67 维）**：见下表。

| 本体下标 | 含义 |
|---|---|
| 0–2、3–5 | B 系角速度 rad/s ×0.2，单位重力投影 R_WBᵀ·(0,0,−1) |
| 6–17、18–33 | 12 腿角减默认角，16 关节速度减默认速度后 ×0.05 |
| 34–49 | 前一底层步实际采用的原始 16 维动作，重置清零，切技能保留 |
| 50–52、53 | 技能独热码和计时，52 与 53 恒零 |
| 54–56、57–58、59 | Rolling/Trot/Bound 独热码，Climb 时全零。相位正弦与余弦，剩余周期数 |
| 60–65、66 | 命令 [4:10] 与 busy，双技能 busy 恒零 |

两个技能 logits 经 allowed 掩码再取最大，选中分支均值经 tanh，传给执行器的命令宽度补齐到 12。平地程序对 Gait 的前后命令另限至 ±1.5 m/s。下列范围是仿真命令解码，不能推定硬件安全边界。

- Gait 命令依次为 vx ±1.5 m/s（历史配置为 ±2 m/s，缺失 gait_vx_max 时按旧值解析）、vy ±1 m/s、wz ±π rad/s、高度 0.22–0.46 m、频率 1.5–4 Hz、三相位、支撑比例、摆腿高度 0–0.10 m、Roll/Pitch 各 ±20°（输入 rad）。Rolling 频率置 2.5，支撑比 1，相位参数、摆高和时钟清零，保持 0.4 s。Trot/Bound 由最近相位模板及受限偏移确定，支撑比 0.5，保持一周期。保持时锁定 [4:10]，只允许 Gait，速度、高度和姿态可改。
- Climb 目标命令为 vx 0.5–1.5 m/s、vy 恒零、wz ±π rad/s。切入时取上一拍下发的 Gait vx 命令（单位 m/s，未乘观测缩放系数），限幅至 [−1, 1.5] m/s 作为起点。重置后直接切入从 0 开始。自切入首步起，50 Hz 每步最多向目标变化 0.04 m/s，连续选中时沿用上一拍平滑值。双技能执行无需机身线速度估计。
- [Skill 观测](../../src/go2w_nav/planner/skill_interface/observations.py)由角速度、重力、命令、腿角偏差、关节速度偏差、上次动作组成。公共原始分量先限至 ±100，角速度和关节速度再分别乘 0.2 与 0.05。Gait 命令前四项乘 [2,2,0.25,2]，末尾追加四个时钟，共 66 项。Climb 使用斜坡后的实际速度命令，共 53 项。

## 关节和物理目标

| 策略下标 | 同组次序 | 仓库 SDK 名单下标 | 默认值与目标 |
|---|---|---|---|
| 0–3 hip | FL FR RL RR | 3 0 9 6 | 0 + 0.25a rad |
| 4–7 thigh | FL FR RL RR | 4 1 10 7 | 0.8 + 0.25a rad |
| 8–11 calf | FL FR RL RR | 5 2 11 8 | −1.5 + 0.25a rad |
| 12–15 foot | FL FR RL RR | 13 12 15 14 | 10a rad/s |


关节顺序和硬件侧投影见[关节映射](../control/lowlevel/README.md)。
