#!/bin/bash
# Use only this verified package on the target Orin; no ROS environment.
set -euo pipefail
umask 077
cd "$(dirname "$(readlink -f "$0")")"
export HOME="$PWD/home" TMPDIR="$PWD/tmp" CUDA_CACHE_PATH="$PWD/cache"
mkdir -p "$HOME" "$TMPDIR" "$CUDA_CACHE_PATH"
sha256sum --quiet -c package.sha256
tool=/usr/src/tensorrt/bin/trtexec
for net in gait climb flat mixed; do
    [[ ! -e "$net.engine" ]] || exit 4
    echo "Building $net (FP32)"
    if ! timeout -k 5 240 nice -n 10 "$tool" --onnx="$net.onnx" --noTF32 --buildOnly \
       --memPoolSize=workspace:256 --saveEngine="$net.engine" >"$net.build.log" 2>&1; then
        tail -16 "$net.build.log"
        exit 5
    fi
    test -s "$net.engine"
    grep -E 'Engine built|PASSED' "$net.build.log" | tail -2
done
sha256sum gait.engine climb.engine flat.engine mixed.engine > engines.sha256
