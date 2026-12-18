#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")/connection.bash"

orin_ssh "$(cat project_env.bash)" < project_check.py
