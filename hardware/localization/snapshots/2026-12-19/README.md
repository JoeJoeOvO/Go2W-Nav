# 2026-12-19 机载定位测试源码快照

从 Orin 项目 `/home/unitree/Go2W-Parkour/standalone-v1/localization/` 同步。三个目录名保留机载原名，各自包含构建文件、C++ 收包与定位记录程序、运行入口、合成输入和位姿统计程序。15 个文件已逐项核对 SHA-256。未复制构建产物、日志、传感器原始数据、设备配置或结束标记。

| 实验 | 源码目录 | 采集时间上限 | 机载 logs 下的实测目录 |
|---|---|---|---|
| 拔线静止 | [disconnect.qolYRW1x](disconnect.qolYRW1x/) | 75 秒 | `disconnect_static_diagnostic.4ZERbiR5` |
| 原厂遥控往返 | [manual.XklExTFx](manual.XklExTFx/) | 150 秒 | `track_manual_diagnostic.ZQIXL09N` |
| 走廊回环 | [loop.sapRBwyz](loop.sapRBwyz/) | 480 秒，可提前结束 | `track_loop_diagnostic.d4ZedI93` |

## 复现范围

这些是原始源码副本，未替换[独立部署版本](../../README.md)的默认入口，也不会随日常工具更新自动下发。三个版本共用主项目的 `env.bash`、`mid360.yaml`、FAST-LIO 和 ROS 消息安装目录。测试当时由 SSH 单独启动后台进程，外层的断线计时与网络恢复没有包含在这五个源文件中。

回环版的 `probe.cpp` 固定检查原目录下的 `finish.request`。这次运行结束后机载原目录中留有该标记。**不要直接从旧目录重新启动实机记录**。再次部署时应在新工作目录的副本里将标记路径改为本次记录专用路径，并重新编译。原始快照保留不动。

## 在同版 Orin 上验证模拟输入

先按主项目说明部署独立环境。将选中的快照目录复制到机载项目下一个新的空目录，在该目录中运行以下命令。这里只编译并运行模拟数据，无需接触实机雷达或开启控制。普通电脑缺少 Foxy 和项目消息时不能直接编译。

```bash
env -i PATH=/usr/bin:/bin LANG=C.UTF-8 bash --noprofile --norc -c '
  set -eo pipefail
  dir=$(pwd -P)
  source /home/unitree/Go2W-Parkour/standalone-v1/localization/env.bash
  source "$W/install/local_setup.bash" </dev/null
  nice -n 10 cmake -S "$dir" -B "$dir/build" -DBUILD_TESTING=OFF
  nice -n 10 cmake --build "$dir/build" -j1
  bash "$dir/run.bash" synthetic
'
```
