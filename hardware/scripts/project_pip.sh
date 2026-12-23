#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")/connection.bash"
/usr/bin/python3 -IB setup/project_pip.py | orin_ssh 'timeout 55s /home/unitree/Go2W-Parkour/.venv/bin/python3 -IBu -'
