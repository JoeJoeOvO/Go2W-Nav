# Sent over SSH. Keep stdin for the project Python program.
set -e
cd /home/unitree/Go2W-Parkour
bash scripts/enter.sh --check </dev/null
exec timeout 90s /usr/bin/env -i PATH=/usr/bin:/bin LANG=C.UTF-8 USER=unitree LOGNAME=unitree \
    GO2W_ROOT="$PWD" HOME="$PWD/.home" TMPDIR="$PWD/.tmp" \
    XDG_CACHE_HOME="$PWD/.cache" ROS_HOME="$PWD/.ros" \
    ROS_LOG_DIR="$PWD/logs/ros" COLCON_HOME="$PWD/.colcon" \
    PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PIP_REQUIRE_VIRTUALENV=1 \
    ROS_DOMAIN_ID=67 ROS_LOCALHOST_ONLY=1 OPENBLAS_NUM_THREADS=1 \
    /bin/bash --noprofile --norc -c '
    source /opt/ros/foxy/setup.bash </dev/null || exit 2
    overlay="$GO2W_ROOT/standalone-v1/localization/install/local_setup.bash"
    if [ -f "$overlay" ]; then source "$overlay" </dev/null || exit 2; fi
    export VIRTUAL_ENV="$GO2W_ROOT/.venv"
    export PATH="$VIRTUAL_ENV/bin:$PATH"
    cd / || exit 1
    exec python3 -Bu -
    '
