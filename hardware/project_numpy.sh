#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")/connection.bash"

{
    /usr/bin/python3 -IB project_numpy.py || exit 1
    cat project_check.py
} | orin_ssh "$(cat project_env.bash)"
