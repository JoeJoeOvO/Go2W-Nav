#!/bin/bash
set -euo pipefail
umask 077
base=/home/unitree/Go2W-Parkour
here=$(dirname "$(readlink -f "$0")")
package=$(dirname "$here")
[[ $(realpath "$package") == "$base"/inference/trt-* && -O "$package" ]] || exit 2
cd "$here"
sha256sum --quiet -c runner.sha256
exec env -i PATH=/usr/bin:/bin LANG=C.UTF-8 HOME="$package/home" TMPDIR="$package/tmp" \
    CUDA_CACHE_PATH="$package/cache" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    GO2W_INFERENCE_PACKAGE="$package" timeout -k 5 90 "$base/.venv/bin/python" -IB "$here/runtime.py"
