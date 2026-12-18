#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")/connection.bash"
orin_ssh 'sh -s' <<'REMOTE'
export LC_ALL=C
echo '---- 只读检查开始 ----'
printf '机型  '
if [ -r /proc/device-tree/model ]; then tr -d '\000' < /proc/device-tree/model; echo; else echo '未知'; fi
printf '架构  '; uname -m
printf '系统  '; sed -n 's/^PRETTY_NAME=//p' /etc/os-release
printf 'Jetson 系统版本  '
if [ -r /etc/nv_tegra_release ]; then head -1 /etc/nv_tegra_release | cut -d, -f1,2; else echo '未知'; fi
printf 'ROS 安装目录  '
if [ -d /opt/ros ]; then ls -1 /opt/ros | paste -sd ' ' -; else echo '未发现 /opt/ros'; fi
echo '有线网口及本地 IPv4 地址'
ip -4 -o addr show | awk '$2 ~ /^(eth|en|br)/ && $4 ~ /^192[.]168[.]/ {print $2,$4}'
echo '正在运行的相关程序名（如有）'
ps -eo comm= | grep -Ei 'livox|mid360|fast.?lio|lio_sam|unitree|roscore|rosmaster|roslaunch|ros2|pointlio' | sort -u
echo '---- 只读检查完成 ----'
REMOTE
