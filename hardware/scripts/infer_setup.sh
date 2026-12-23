#!/bin/bash
# Install a versioned runner into an existing target package. Verify before execution.
set -eo pipefail
[[ $# == 1 && $1 =~ ^trt-[0-9a-f]{16}$ ]] || exit 2
pkg=$1
set --
source "$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")/lio_connection.bash"
cd inference
files=(runtime.py check.bash)
id=$(sha256sum "${files[@]}" | sha256sum |cut -c1-16)
base=/home/unitree/Go2W-Parkour/inference/$pkg
target=$base/runner-$id
echo "Runner $target"
tar -cf - "${files[@]}" | lio_ssh "set -eo pipefail; umask 077; cd $base; [[ \$(pwd -P) == $base ]]; mkdir runner-$id; cd runner-$id; tar -mxf -"
sha256sum "${files[@]}" | lio_ssh "set -eo pipefail; umask 077; cd $target; cat > runner.sha256; sha256sum -c runner.sha256"
