# Go2-W 起立参数来源

Copyright (c) 2025, Unitree Robotics Co., Ltd. All rights reserved.
Apache-2.0，见 [LICENCE](LICENCE)。

来自 [Unitree RL Lab 4960b847](https://github.com/unitreerobotics/unitree_rl_lab/tree/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3)。本项目从 deploy/robots/go2w/config/config.yaml 提取 Passive.kd 和 FixStand 的 kp、kd、ts、qs，转换为 JSON，省略代表初始反馈的空向量以及遥控绑定和策略路径。原 YAML 的 SHA-256 为 `81c1da6411fcfae62162e6c0c21a26f2d789ea8582821c1a948f02489f499e97`。

参考 deploy/include/FSM/State_Passive.h、State_FixStand.h 和 deploy/include/LinearInterpolator.h。起始命令来自被动阶段的反馈。原始起点读取 16 项，后两帧各 12 项，原插值器按左端向量长度访问右端。本项目只对 12 条腿部通道插值。四轮位置增益为零，速度目标固定为零。没有引入上游设备通信、状态切换或策略执行代码。
