#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")/connection.bash"

orin_ssh "$(cat setup/project_env.bash)" < setup/project_check.py
