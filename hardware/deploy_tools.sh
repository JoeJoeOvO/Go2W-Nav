#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")/lio_connection.bash"
tar -cf - onboard.bash dispatch.bash project_check.py project_state.py project_inputs.py state_probe.py \
    orin_receive.py inspect_lio.py project_replay.py -C localization audit.py run.bash synthetic.py |
lio_ssh 'set -e
umask 077
cd /home/unitree/Go2W-Parkour/standalone-v1
test "$(pwd -P)" = /home/unitree/Go2W-Parkour/standalone-v1
test -x localization/probe-build/probe
test -x localization/install/fast_lio/lib/fast_lio/fastlio_mapping
test -f localization/install/unitree_go/share/unitree_go/local_setup.bash
dir=$(mktemp -d tools.XXXXXXXX)
tar -xmf - -C "$dir"
bash "$dir/onboard.bash" audit
bash "$dir/onboard.bash" synthetic
bash "$dir/onboard.bash" replay
test ! -e tools || test -L tools
ln -s "$dir" "$dir.link"
mv -Tf "$dir.link" tools
echo "工具已部署 $dir"'
