#!/bin/bash
set -eo pipefail
folder=$(realpath -e "${1:?需要本机导出目录}")
set --
source "$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")/lio_connection.bash"
files=(manifest.json package.sha256 {gait,climb,flat,mixed}.{onnx,npz})
(cd "$folder" && sha256sum --quiet -c package.sha256)
base=/home/unitree/Go2W-Parkour/inference
id=$(cat "$folder/package.sha256" inference/build.bash | sha256sum | cut -c1-16)
echo "Package trt-$id"
remote="$base/trt-$id"
tar -cf - -C "$folder" "${files[@]}" -C "$PWD/inference" build.bash |
    lio_ssh "set -eo pipefail; umask 077; cd $base; [[ \$(pwd -P) == $base ]]; mkdir trt-$id; cd trt-$id; tar -mxf -"
(cd inference && sha256sum build.bash; cd "$folder" && sha256sum package.sha256) |
    lio_ssh "cd $remote && sha256sum --quiet -c - && exec /usr/bin/env -i PATH=/usr/bin:/bin LANG=C.UTF-8 /bin/bash build.bash"
