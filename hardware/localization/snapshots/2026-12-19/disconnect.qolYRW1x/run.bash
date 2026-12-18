#!/usr/bin/env bash
# Short, nonpersistent diagnostics, no controller or other networked ROS domain.
set -eo pipefail
if [[ ${1:-} == static_diagnostic && ( $# != 4 || ${4:-} != once ) ]]; then
    echo '已拒绝。静止定位需要重新确认单次零 CRC 诊断。' >&2
    exit 2
fi
tools=$(cd "$(dirname "$0")" && pwd -P)
source /home/unitree/Go2W-Parkour/standalone-v1/localization/env.bash
source install/local_setup.bash </dev/null
[[ "$ROS_LOCALHOST_ONLY" == 1 && "$ROS_DOMAIN_ID" == 67 ]] || exit 2
exec 9>"$W/run/check.lock"
flock -n 9 || exit 3
case "$1" in
    synthetic)
        echo '仅运行模拟房间和模拟 IMU，未读取传感器。'
        dir=$(mktemp -d "$W/tmp/fixture.XXXXXXXX")
        clear_fixture() {
            rm -f -- "$dir/points.raw" "$dir/imu.bin"
            rmdir -- "$dir"
        }
        trap clear_fixture EXIT
        python3 -IB "$tools/synthetic.py" "$dir"
        args=("$dir")
        limit=25 ;;
    static_diagnostic)
        args=("$2" "$3")
        limit=90 ;;
    *) exit 2 ;;
esac
ns="/go2w_probe_$$"
out=$(mktemp -d "$W/logs/disconnect_$1.XXXXXXXX")
echo "诊断记录 $out"
mapping="$W/install/fast_lio/lib/fast_lio/fastlio_mapping"
[[ -x "$mapping" && -x "$tools/build/probe" ]] || exit 5
# Redirect absolute FAST-LIO output names as well as relative topics.
nice -n 5 "$mapping" --ros-args --params-file "$W/mid360.yaml" -r __ns:="$ns" \
    -r /Odometry:="$ns/odom" -r /tf:="$ns/tf" -r /tf_static:="$ns/tf_static" \
    -r /cloud_registered:="$ns/registered" -r /cloud_registered_body:="$ns/body" \
    -r /cloud_effected:="$ns/effected" -r /Laser_map:="$ns/map" -r /path:="$ns/path" \
    >"$out/mapping.log" 2>&1 &
pid=$!
finish() {
    if kill -0 "$pid" 2>/dev/null; then
        kill -INT "$pid" 2>/dev/null || :
        for i in {1..30}; do kill -0 "$pid" 2>/dev/null || break; sleep .1; done
        kill -TERM "$pid" 2>/dev/null || :
    fi
    wait "$pid" 2>/dev/null || :
}
cleanup() {
    finish
    if [[ -n ${dir:-} ]]; then clear_fixture; fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM HUP
if ! timeout -k 2 "$limit" "$tools/build/probe" "$1" "$ns" "${args[@]}" >"$out/poses.log" 2>&1; then
    tail -6 "$out/mapping.log"
    tail -4 "$out/poses.log"
    exit 6
fi
cleanup
trap - EXIT
tail -1 "$out/poses.log"
tail -6 "$out/mapping.log"
python3 -IB "$tools/audit.py" "$out/poses.log" | tee "$out/summary.txt"
if [[ "$1" == synthetic ]]; then
    grep -q '^RESULT synthetic .* gaps 0 0 zero_crc_cloud 0$' "$out/poses.log"
    [[ $(grep -c '^POSE ' "$out/poses.log") -ge 50 ]]
    ln -sfn "$out" "$W/logs/latest-disconnect-synthetic"
fi
