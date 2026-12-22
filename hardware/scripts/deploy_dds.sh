#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")/lio_connection.bash"
(cd third_party/dds && sha256sum -c SHA256SUMS)
bundle_tar third_party/dds/{SHA256SUMS,cyclonedds-0.10.2.tar.gz,rmw_cyclonedds-0.7.11.tar.gz} localization/build_dds.bash |
lio_ssh 'set -e
umask 077
cd /home/unitree/Go2W-Parkour/standalone-v1
test "$(pwd -P)" = /home/unitree/Go2W-Parkour/standalone-v1
tar -xmf -
cd localization
timeout 600 env -i PATH=/usr/bin:/bin LANG=C.UTF-8 bash ./build_dds.bash >dds-build.log 2>&1 || { tail -18 dds-build.log; exit 1; }
tail -3 dds-build.log'
