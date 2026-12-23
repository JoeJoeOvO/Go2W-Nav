#!/usr/bin/env bash
# Foreground SSH master, limited to one local OS user. No keys installed on the Orin.
set -euo pipefail
source "$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")/connection.bash"
dir=/run/user/$(id -u)
[[ -O "$dir" && $(stat -c %a "$dir") == 700 ]] || exit 2
control="$dir/go2w-lio-$$.sock"
echo '登录后请保持本窗口打开。Ctrl+C 可随时断开，30 分钟后自动断开。'
echo "本机临时连接编号 $$"
timeout --foreground 1800 ssh -4 -M -N -T -F /dev/null -b "$src" -S "$control" \
  -o ConnectTimeout=6 -o ServerAliveInterval=10 -o ServerAliveCountMax=3 \
  -o HostKeyAlgorithms=ssh-ed25519 -o StrictHostKeyChecking=yes -o UpdateHostKeys=no \
  -o UserKnownHostsFile="$known" -o GlobalKnownHostsFile=/dev/null \
  -o ClearAllForwardings=yes -o ForwardAgent=no -o NumberOfPasswordPrompts=1 "unitree@$host"
