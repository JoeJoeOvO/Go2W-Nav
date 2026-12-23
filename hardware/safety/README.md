# 原厂 SDK 与控制权检查

建立项目临时 SSH 后，在电脑仓库根目录运行 `bash hardware/deploy.sh safety_authority`。默认检查模式和状态。可选 `--inventory` 查询服务，`--ownership` 观察控制权相关流量。这些入口不切换模式或下发电机目标。

## 重建 SDK 依赖

SDK 来自 [宇树 2.0.2](https://github.com/unitreerobotics/unitree_sdk2/tree/811bc77cdcffb4691d4b40172f9a57857bf6cffb)，已核对公开标签及提交。机载项目独立保留头文件、ARM64 库和许可证，构建和运行无需其他工作区。新机重建时在该提交的干净仓库用 `git archive 811bc77cdcffb4691d4b40172f9a57857bf6cffb -- LICENSE licenses include thirdparty/include thirdparty/lib/aarch64 lib/aarch64` 导出，将归档内容按原结构解到 Orin 项目下空的 `standalone-v1/authority-sdk-2.0.2`，保留库软链接。脚本校验整棵目录的文件摘要和两个库链接，独立编译在 `authority-源码摘要前16位`。无需改共享库路径、系统时间或开机服务。
