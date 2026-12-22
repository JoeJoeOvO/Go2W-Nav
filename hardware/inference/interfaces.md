# 部署模型接口

[使用与复现](../README.md) · [检查点门槛](contract.py) · [主线执行器](../../src/go2w_nav/planner/skill_interface/executor.py) · [主线感知](../../src/go2w_nav/perception)

## 版本和换模

固定 `go2w-gait-climb-v3/10hz/67+3/12-3`。顺序为 Gait、Climb。两者都是 `models/skills/<name>/model_005000.pt`，配套 `provenance.json`。按仓库 loader 校验哈希、任务、轮次、结构和归一化。Actor 隐层 512/256/128，ELU，无 Actor 观测归一化。

| Skill | SHA-256 |
|---|---|
| Gait | `0ff5cf75f9be19ec9dac915614893b40274d3635aacbbe2deb6b7971f297b4e1` |
| Climb | `2dda2b0773dd8e64aad4bddd47dadd2e948b4a1692d129c4848aba99b6ac833b` |

- 模型交接保留代码提交、训练配置、训练轮次、任务或 Mixed16 全部地形配置、Planner 文件 SHA-256、两份冻结技能及来源、坐标/关节映射版本和独立标定记录。运行摘要返回文件哈希和按排序紧凑 JSON 编码的配置哈希，配置范围为 config、可选 terrain_configs 和 ppo。代码提交和设备标定由交接记录另行绑定。
- 部署配置要求 scan_delta=true、categorical_gait=false、legacy_skill_commands=false、rolling_hold=0.4、climb_vx_max=1.5、pointcloud_dr=false、延迟上下限均为 −1（按默认关闭解析为零）、navigation_version=2，时间间隔 0.005/0.02/0.1 s。Mixed16 另核对 16 个 profile。缺失 climb_vx_max 的旧配置会被拒绝。

只从可信项目清单加载经过摘要校验的权重。换模步骤见 [模型部署](README.md)。

## 坐标和时序

扫描与捕获位姿配对。机身采用前左上坐标系，四元数为 wxyz。机载端按 [frames.py](../perception/frames.py) 检查相邻扫描、姿态及到达时间，并估计当前位姿。该估计不能替代传感器时间同步。

- [观测代码](../../src/go2w_nav/tasks/observations.py)的目标为 Rz(−yaw(t))·(goal_W−p_WB(t))，单位 m，保留目标支撑面相对高度。位姿差为 Rz(−yaw(tₛ))·(p_WB(t)−p_WB(tₛ)) 和包裹到 ±π 的 yaw(t)−yaw(tₛ)，四项分别再限至 ±2。取最后已交付扫描的采集位姿。
- 网络 OCC 输入按 C、Z、Y、X 排列，维度为 2×18×32×48。[打包](../control/controller.py)将网格值 ≥2 转为占据通道，≥1 转为已知通道。Planner 每 100 ms 计算一次，技能每 20 ms 更新一次。

## 观测和命令


[NumPy 组装函数](observations.py)不依赖 ROS 或 PyTorch。调用方须先核对 SDK 槽位和单位、IMU 安装方向及时间一致性。只接受前 16 个候选槽位，设备的其他槽位不进入网络。角速度和投影重力在机身系，目标与位姿差使用统一世界系下的当前及扫描位姿。Planner 在选择技能前取执行器快照，Skill 在选择命令并更新速度平滑后取快照。两者都使用上一拍动作。组装函数不执行切换、保持、限幅、调度或下发，不独立推断执行器状态。

本体下标从 0 起，表内范围包含两端，代码切片左闭右开。高层使用 67+3+4，图像另编码为 128 维。无机身线速度输入项。

| 本体下标 | 含义 |
|---|---|
| 0–2、3–5 | B 系角速度 rad/s ×0.2，单位重力投影 R_WBᵀ·(0,0,−1) |
| 6–17、18–33 | 12 腿角减默认角，16 关节速度减默认速度后 ×0.05 |
| 34–49 | 前一底层步实际采用的原始 16 维动作，重置清零，切技能保留 |
| 50–52、53 | 技能独热码和计时，52 与 53 恒零 |
| 54–56、57–58、59 | Rolling/Trot/Bound 独热码，Climb 时全零。相位正弦与余弦，剩余周期数 |
| 60–65、66 | 命令 [4:10] 与 busy，双技能 busy 恒零 |

两个技能 logits 经 allowed 掩码再取最大，选中分支均值经 tanh，传给执行器的命令宽度补齐到 12。平地程序对 Gait 的前后命令另限至 ±1.5 m/s。下列范围是仿真命令解码，不能推定硬件安全边界。

- Gait 命令依次为 vx ±2 m/s、vy ±1 m/s、wz ±π rad/s、高度 0.22–0.46 m、频率 1.5–4 Hz、三相位、支撑比例、摆腿高度 0–0.10 m、Roll/Pitch 各 ±20°（输入 rad）。Rolling 频率置 2.5，支撑比 1，相位参数、摆高和时钟清零，保持 0.4 s。Trot/Bound 由最近相位模板及受限偏移确定，支撑比 0.5，保持一周期。保持时锁定 [4:10]，只允许 Gait，速度、高度和姿态可改。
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
