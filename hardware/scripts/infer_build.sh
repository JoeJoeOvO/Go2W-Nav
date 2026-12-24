#!/bin/bash
set -eo pipefail
[[ $# == 1 || ( $# == 2 && $2 == --local-only ) ]] || exit 2
local_only=${2-}
raw_arg="${1:?需要本机导出目录}"
[[ ! -L "$raw_arg" ]] || exit 3
folder=$(realpath -e "$raw_arg")
[[ -d "$folder" && ! -L "$folder/package.sha256" && -f "$folder/package.sha256" ]] || exit 3
set --
# Validate every line, filename whitelist, and SHA-256 locally BEFORE requiring an active SSH session
mapfile -t sha_lines < "$folder/package.sha256"
(( ${#sha_lines[@]} == 7 || ${#sha_lines[@]} == 9 || ${#sha_lines[@]} == 13 )) || exit 3
pkg_files=()
for line in "${sha_lines[@]}"; do
    [[ $line =~ ^[0-9a-f]{64}\ \ ([a-z][a-z0-9_]*\.(json|onnx|npz))$ ]] || exit 4
    f="${BASH_REMATCH[1]}"
    [[ -f "$folder/$f" && ! -L "$folder/$f" && "$(realpath -e "$folder/$f")" == "$folder/$f" ]] || exit 4
    pkg_files+=("$f")
done
sorted_list=$(printf '%s\n' "${pkg_files[@]}" | LC_ALL=C sort | paste -sd, -)
custom_expected="climb.npz,climb.onnx,gait.npz,gait.onnx,manifest.json,planner.npz,planner.onnx"
v3_expected="climb.npz,climb.onnx,flat.npz,flat.onnx,gait.npz,gait.onnx,manifest.json,mixed.npz,mixed.onnx"
v4_expected="bound.npz,bound.onnx,climb.npz,climb.onnx,manifest.json,mixed.npz,mixed.onnx,pcdr_mixed.npz,pcdr_mixed.onnx,rolling.npz,rolling.onnx,trot.npz,trot.onnx"
[[ $sorted_list == "$custom_expected" || $sorted_list == "$v3_expected" || $sorted_list == "$v4_expected" ]] || exit 4
(cd "$folder" && sha256sum --quiet -c package.sha256)
here=$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")
cd -- "$here/.."
files=(package.sha256 "${pkg_files[@]}")
base=/home/unitree/Go2W-Parkour/inference
id=$(cat "$folder/package.sha256" inference/build.bash | sha256sum | cut -c1-16)
echo "Package trt-$id"
remote="$base/trt-$id"
[[ ${GO2W_EXPECTED_TRT:-trt-$id} == trt-$id ]] || { echo '包名与计划不符。' >&2; exit 4; }
if [[ $local_only == --local-only ]]; then exit 0; fi
source "$here/lio_connection.bash"
pins=$(cd inference && sha256sum build.bash; cd "$folder" && sha256sum package.sha256)
tar -cf - -C "$folder" "${files[@]}" -C "$PWD/inference" build.bash |
    lio_ssh "
set -euo pipefail
umask 077
cd $base
[[ \$(pwd -P) == $base && -O . ]]
lock=$base/../logs/flat/session.lock
if [[ -e \$lock ]]; then
    exec 9<\$lock
    flock -n 9 || { echo '机载任务运行中，未开始换包。' >&2; exit 3; }
fi
if [[ -d $remote ]]; then
    cat >/dev/null
else
    tmp=\$(mktemp -d $base/.trt.XXXXXXXX)
    trap 'rm -rf -- \"\$tmp\"' EXIT
    cd \"\$tmp\"
    tar --no-same-owner -mxf -
    printf '%s\n' '$pins' | sha256sum --quiet -c -
    /usr/bin/env -i PATH=/usr/bin:/bin LANG=C.UTF-8 /bin/bash build.bash
    cd $base
    mv -Tn \"\$tmp\" $remote
fi
cd $remote
[[ \$(pwd -P) == $remote && -O . && -z \$(find . -maxdepth 1 -type l -print -quit) ]]
printf '%s\n' '$pins' | sha256sum --quiet -c -
sha256sum --quiet -c package.sha256
sha256sum --quiet -c engines.sha256
echo 'Verified $remote'
"
