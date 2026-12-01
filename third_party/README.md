# 来源与许可

- `src/go2w_nav/common/rl/` 的 ActorCritic、PPO、存储、网络和工具来自 OmniBot 中的 RSL-RL 实现，保留了 MLP PPO 和分布式更新路径。版权与 BSD-3-Clause 声明保留在源码及 `licenses/RSL-RL-LICENSE`。
- `common/rl/isaac_wrapper.py` 来自本机 Isaac Lab 的 `isaaclab_rl/rsl_rl/vecenv_wrapper.py`，只改成项目内 VecEnv 导入，许可见 `licenses/IsaacLab-LICENSE`。
- climb 所需的 M20 奖励函数来自 OmniBot 的移植实现，保留 `licenses/m20-LICENSE` 和 `licenses/robot_lab-LICENSE`。
- Go2W USD 资产来自原仓库，只保留实际引用的五个 USD 文件。原资产配置标明模型参考 Unitree 的 unitree_ros。未在此另行声明资产所有权或更改其许可。
- 三技能任务与配置来源见 `docs/sources.json`。本项目未复制原仓库训练好的策略权重。

这里保留来源和许可说明，不包含外部比较框架。
