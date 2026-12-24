#!/usr/bin/env bash
# Workstation entry for the attended 3 m loop. No pre-filled authorization.
set -euo pipefail
cd -- "$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")/.."
args=("$@")
set --
case ${#args[@]} in
    0) [[ -t 0 && -t 1 ]] || { echo '请使用交互终端启动。' >&2; exit 2; } ;;
    1) [[ ${args[0]} == --version ]] || exit 2 ;;
    2) [[ ( ${args[0]} == status || ${args[0]} == finish-loop ) && ${args[1]} =~ ^[0-9a-f]{16}$ ]] || exit 2 ;;
    *) exit 2 ;;
esac
if [[ ${args[0]-} == --version ]]; then
    source ./scripts/bundle.bash
    source ./device.local
else
    source ./scripts/connection.bash
fi
trt_pkg=${loop_package:-trt-c9820579c0360052}
if [[ -e loop.local || -L loop.local ]]; then
    [[ -f loop.local && -O loop.local && ! -L loop.local ]] || exit 3
    trt_pkg=$(cat loop.local)
    [[ $trt_pkg =~ ^trt-[0-9a-f]{16}$ ]] || { echo '本机模型绑定损坏，已停止。' >&2; exit 3; }
fi
source ./scripts/flat_release.bash
echo "3 米循环待命  ${entry##*/}  $trt_pkg"
if [[ ${args[0]-} == --version ]]; then
    echo "本地计算，未连接机器人。配套版本 ${dest##*/}"
    exit 0
fi
# Keep stdin attached for the on-device confirmation. Only the exact build
# selected above may run, even on devices without a fixed shortcut yet.
body=$(flat_loop_script)
[[ $body != *"'"* ]] || exit 2
digest=$(printf '%s\n' "$body" | sha256sum | cut -d' ' -f1)
remote="
fixed=/home/unitree/Go2W-Parkour/loop.sh
if test -e \$fixed || test -L \$fixed; then
    test -f \$fixed && test ! -L \$fixed &&
        echo \"$digest  \$fixed\" | sha256sum -c --quiet - ||
        { echo '电脑和机载固定入口不一致，未启动。' >&2; exit 3; }
fi
exec /bin/bash -c '$body' loop.sh"
if (( ${#args[@]} )); then
    orin_ssh "$remote ${args[0]} ${args[1]}"
else
    orin_ssh -t "$remote"
fi
