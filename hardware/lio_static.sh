#!/usr/bin/env bash
# Explicitly opt into a single static diagnostic with unverified cloud payloads.
set -euo pipefail
source "$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")/connection.bash"
[[ ${GO2W_STATIC_CRC_DIAGNOSTIC:-} == once ]] || { echo '请先确认机器人静止且允许单次零 CRC 诊断。' >&2; exit 2; }
project_run static_diagnostic "$host" "$lidar" "$GO2W_STATIC_CRC_DIAGNOSTIC"
