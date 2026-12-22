#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")/connection.bash"
orin_ssh 'timeout 45s /usr/bin/python3 -IBu -' < setup/init_project.py
