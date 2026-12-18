#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")/connection.bash"

# Use the project interpreter in a short-lived reader on the robot's existing ROS domain.
# The isolated project shell and its default localhost-only domain remain unchanged.
orin_ssh 'timeout 22s bash --noprofile --norc -c "
    cd / || exit 1
    root=/home/unitree/Go2W-Parkour
    bash \$root/scripts/enter.sh --check </dev/null || exit 1
    export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
    export PYTHONIOENCODING=utf-8 ROS_LOG_DIR=\$root/logs/ros ROS_HOME=\$root/.ros
    source /opt/ros/foxy/setup.bash </dev/null || exit 1
    source /home/unitree/cyclonedds_ws/install/local_setup.bash </dev/null || exit 1
    if test -d /home/unitree/cyclonedds_ws/install/rmw_cyclonedds_cpp || test -f /opt/ros/foxy/lib/librmw_cyclonedds_cpp.so; then
        export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
    fi
    exec \$root/.venv/bin/python3 -Bu -
    "' < project_state.py
