# Source in a clean subprocess, using the Orin ROS system Python for the C++ build.
set -eo pipefail
umask 077
W=/home/unitree/Go2W-Parkour/standalone-v1/localization
[[ $(realpath "$W") == "$W" && -O "$W" ]] || exit 1
cd "$W"
export HOME="$W/home" TMPDIR="$W/tmp" ROS_HOME="$W/ros" ROS_LOG_DIR="$W/logs/ros" COLCON_HOME="$W/colcon"
export XDG_CACHE_HOME="$W/cache" XDG_CONFIG_HOME="$W/config" XDG_RUNTIME_DIR="$W/run"
export ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=67 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CMAKE_BUILD_PARALLEL_LEVEL=2 MAKEFLAGS=-j2 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
mkdir -p "$HOME" "$TMPDIR" "$ROS_HOME" "$ROS_LOG_DIR" "$COLCON_HOME" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_RUNTIME_DIR"
source /opt/ros/foxy/setup.bash </dev/null
