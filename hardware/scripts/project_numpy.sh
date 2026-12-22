#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")/connection.bash"

{
    /usr/bin/python3 -IB setup/project_numpy.py || exit 1
    cat setup/project_check.py
} | orin_ssh "$(cat setup/project_env.bash)"
