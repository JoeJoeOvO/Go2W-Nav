#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")/connection.bash"
orin_ssh 'timeout 15s /usr/bin/python3 -IBu -' < inspect_lio.py
