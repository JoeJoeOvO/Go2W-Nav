#!/bin/bash
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
if [[ ${1:-} == static_diagnostic && $# == 5 && $4 == once && $5 =~ ^(12|90|180|300|390)$ ]]; then
    export OCC_SECONDS=$5
elif [[ $# == 5 && $1 == static_diagnostic && $4 == once && $5 == linked && ${OCC_LINK_FD:-} =~ ^[0-9]+$ ]]; then
    export OCC_SECONDS=linked
else
    echo "缺少本次授权或参数错误" >&2
    exit 2
fi
source /home/unitree/Go2W-Parkour/standalone-v1/localization/env.bash
source install/local_setup.bash </dev/null
[[ "$ROS_LOCALHOST_ONLY" == 1 && "$ROS_DOMAIN_ID" == 67 ]] || exit 2
exec 9>"$W/run/check.lock"
flock -n 9 || exit 3
[[ $(df -Pk "$W"|awk 'END {print $4}') -gt 1048576 ]] || exit 3
args=("$2" "$3")
runner=()
if [[ $OCC_SECONDS != linked ]]; then
    runner=(timeout --foreground -k 2 "$((OCC_SECONDS+18))")
fi
ns="/go2w_probe_$$"
out=$(mktemp -d "$W/logs/occ-$1.XXXXXXXX")
echo "诊断记录 $out"
export OCC_FILE="$out/frames.bin"
echo "$here" >"$out/source"
sha256sum "$W/mid360.yaml" "$here/build/occ_record" > "$out/build.sha256"
mapping="$W/install/fast_lio/lib/fast_lio/fastlio_mapping"
[[ -x "$mapping" && -x "$here/build/occ_record" ]] || exit 5
sha256sum "$mapping" >>"$out/build.sha256"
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
trap finish EXIT
trap 'exit 130' INT TERM HUP
if ! "${runner[@]}" "$here/build/occ_record" "$1" "$ns" "${args[@]}" >"$out/poses.log" 2>&1; then
    tail -6 "$out/mapping.log"
    tail -4 "$out/poses.log"
    exit 6
fi
finish
trap - EXIT

grep -E '^(OCC_DONE|RESULT) ' "$out/poses.log"
grep -q '^RESULT .* gaps 0 0 zero_crc_cloud ' "$out/poses.log"
cd "$out"
sha256sum frames.bin poses.log > record.sha256
echo "OCC_OK ${out##*/}"
