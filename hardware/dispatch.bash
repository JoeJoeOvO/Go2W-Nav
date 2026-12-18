#!/usr/bin/env bash
# The same entry point can be called on the Orin with the workstation disconnected.
set -eo pipefail
umask 077
p=/home/unitree/Go2W-Parkour
base="$p/standalone-v1"
here=$(cd "$(dirname "$0")" && pwd -P)
[[ "$here" == "$base"/tools.* ]] || exit 2
if [[ $1 == synthetic || $1 == static_diagnostic ]]; then
    exec /bin/bash "$here/run.bash" "$@"
fi
source "$base/localization/env.bash"
source "$W/install/local_setup.bash" </dev/null
export VIRTUAL_ENV="$p/.venv" PATH="$p/.venv/bin:$PATH"
cd "$here"
case "$1" in
    audit|state|all_state|inputs)
        ulimit -c 0
        ulimit -v 2097152
        prefix="$W/dds/install"
        [[ -f "$prefix/lib/librmw_cyclonedds_cpp.so" && -f "$prefix/lib/libddsc.so.0.10.2" ]] || exit 4
        export LD_LIBRARY_PATH="$prefix/lib:$LD_LIBRARY_PATH"
        export AMENT_PREFIX_PATH="$prefix:$AMENT_PREFIX_PATH"
        export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
        ;;
esac
case "$1" in
    check) exec python3 -Bu project_check.py ;;
    audit) exec python3 -Bu inspect_lio.py ;;
    replay) exec python3 -Bu project_replay.py ;;
    mid360) exec timeout -k 2 15 python3 -Bu orin_receive.py "$2" "$3" --stats ;;
    view) exec timeout -k 2 28 python3 -Bu orin_receive.py "$2" "$3" ;;
    state|all_state|inputs)
        export ROS_DOMAIN_ID=0 ROS_LOCALHOST_ONLY=0
        export CYCLONEDDS_URI='<CycloneDDS><Domain><General><Interfaces><NetworkInterface name="eth0"/></Interfaces></General></Domain></CycloneDDS>'
        case "$1" in
            state) exec timeout -k 2 23 python3 -Bu project_state.py ;;
            all_state) exec timeout -k 2 18 python3 -Bu state_probe.py ;;
            inputs) exec timeout -k 2 20 python3 -Bu project_inputs.py "$2" "$3" ;;
        esac ;;
    *) echo '请选择 check audit synthetic replay state all_state mid360 view inputs' >&2; exit 2 ;;
esac
