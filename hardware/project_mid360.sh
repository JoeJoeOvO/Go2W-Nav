#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")/connection.bash"

# connection.bash has validated both addresses as IPv4 literals.
{
    printf "import sys\nsys.argv = ['-', '%s', '%s', '--stats']\n" "$host" "$lidar"
    cat orin_receive.py
} | orin_ssh "$(cat project_env.bash)"
