#!/bin/bash
# Use only this verified package on the target Orin; no ROS environment.
set -euo pipefail
umask 077
cd "$(dirname "$(readlink -f "$0")")"
export HOME="$PWD/home" TMPDIR="$PWD/tmp" CUDA_CACHE_PATH="$PWD/cache"
mkdir -p "$HOME" "$TMPDIR" "$CUDA_CACHE_PATH"
sha256sum --quiet -c package.sha256
tool=/usr/src/tensorrt/bin/trtexec
mapfile -t nets < <(awk '$2 ~ /\.onnx$/ { sub(/\.onnx$/, "", $2); print $2 }' package.sha256 | LC_ALL=C sort)
[[ "${nets[*]}" == "climb gait planner" || "${nets[*]}" == "climb flat gait mixed" ||
   "${nets[*]}" == "bound climb mixed pcdr_mixed rolling trot" ]] || exit 3
engines=()
for net in "${nets[@]}"; do
    [[ $net =~ ^[a-z][a-z0-9_]*$ && -f "$net.onnx" && ! -e "$net.engine" ]] || exit 4
    echo "Building $net (FP32)"
    if ! timeout -k 5 240 nice -n 10 "$tool" --onnx="$net.onnx" --noTF32 --buildOnly \
       --memPoolSize=workspace:256 --saveEngine="$net.engine" >"$net.build.log" 2>&1; then
        tail -16 "$net.build.log"
        exit 5
    fi
    test -s "$net.engine"
    grep -E 'Engine built|PASSED' "$net.build.log" | tail -2
    engines+=("$net.engine")
done
sha256sum "${engines[@]}" > engines.sha256
