#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")/lio_connection.bash"
(cd third_party && sha256sum -c --quiet sources.sha256)
tar -cf - third_party/{sources.sha256,fast_lio,livox_ros_driver2,unitree_go,tree} \
  localization/{env.bash,build.bash,compile_probe.bash,CMakeLists.txt,probe.cpp,mid360.yaml} |
lio_ssh 'set -e
umask 077
cd /home/unitree/Go2W-Parkour
test "$(pwd -P)" = /home/unitree/Go2W-Parkour
mkdir standalone-v1
cd standalone-v1
tar -xmf -
cd localization
timeout 900 env -i PATH=/usr/bin:/bin LANG=C.UTF-8 /bin/bash ./build.bash >build.log 2>&1 || { tail -25 build.log; exit 1; }
tail -4 build.log
timeout 180 env -i PATH=/usr/bin:/bin LANG=C.UTF-8 /bin/bash ./compile_probe.bash >probe-build.log 2>&1 || { tail -16 probe-build.log; exit 1; }
tail -3 probe-build.log'
