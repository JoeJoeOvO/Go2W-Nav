# 机载构建的固定源码

本目录只需在电脑上随仓库保留，机载构建直接使用下列文件，部署时不访问上游站点。各子目录保留原许可证文件。原始源码与本项目的消息构建文件均纳入 `sources.sha256`，部署前后均校验。修改上游版本时须重新核对 Foxy 兼容性及消息字段。

| 目录 | 来源 | 使用范围 |
|---|---|---|
| fast_lio | [Ericsii/FAST_LIO_ROS2，2fffc57](https://github.com/Ericsii/FAST_LIO_ROS2/tree/2fffc570a25d0df172720bac034fbdb6a13d2162) | src、include、msg、CMakeLists、package 和 LICENSE。构建副本通过 localization/build.bash 适配 Foxy 的服务回调和 TF、PCL 依赖。 |
| tree | [hku-mars/ikd-Tree，e2e3f4e](https://github.com/hku-mars/ikd-Tree/tree/e2e3f4e9d3b95a9e66b1ba83dc98d4a05ed8a3c4) | FAST-LIO 指定的子模块。该提交只有源码与 README，另附[同一上游后续提供的许可文件](https://github.com/hku-mars/ikd-Tree/blob/c0e36a16b6e4d557d3783b16911207f6398dd478/LICENSE)。 |
| livox_ros_driver2 | [Livox-SDK/livox_ros_driver2，2144554](https://github.com/Livox-SDK/livox_ros_driver2/tree/21445540f0d100dc86a7e6df312dd70bbdb4afdf) | CustomPoint、CustomMsg 和 LICENSE.txt。只编译消息，不引入主动设备驱动。 |
| unitree_go | [unitreerobotics/unitree_ros2，668d1ec](https://github.com/unitreerobotics/unitree_ros2/tree/668d1ec5a05d1c38d3306bdca7d59f2ba3581a88) | LowState、SportModeState 及四个关联类型和 LICENSE。未引入电机控制消息或示例。 |

两个消息包的 CMakeLists.txt 和 package.xml 是本项目的最小构建入口。软件发布前请保留各自的许可与来源说明。

## 状态读取通信库

`dds/` 保存上游源代码压缩包，含各项目原始许可证，完整文件哈希见 `dds/SHA256SUMS`。使用 [Eclipse Cyclone DDS 0.10.2](https://github.com/eclipse-cyclonedds/cyclonedds/tree/0.10.2) 及 [ROS 2 rmw_cyclonedds 0.7.11](https://github.com/ros2/rmw_cyclonedds/tree/0.7.11)。只为本项目在机载目录构建，读取状态的进程显式选择该实现。未替换系统的 DDS 库或安装任何共享服务。
