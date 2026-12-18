#!/usr/bin/env bash
# The same entry point can be called on the Orin with the workstation disconnected.
set -eo pipefail
umask 077
p=/home/unitree/Go2W-Parkour
base="$p/standalone-v1"
here=$(cd "$(dirname "$0")" && pwd -P)
[[ "$here" == "$base"/tools.* ]] || exit 2
exec /usr/bin/env -i PATH=/usr/bin:/bin LANG=C.UTF-8 \
    /bin/bash --noprofile --norc "$here/dispatch.bash" "$@"
