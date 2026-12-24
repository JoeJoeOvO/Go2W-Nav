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
pins=$(sha256sum "${files[@]}")
tar -cf - "${files[@]}" | lio_ssh "
set -euo pipefail
umask 077
cd $base
[[ \$(pwd -P) == $base && -O . ]]
if [[ -d $target ]]; then
    cat >/dev/null
else
    tmp=\$(mktemp -d $base/.runner.XXXXXXXX)
    trap 'rm -rf -- \"\$tmp\"' EXIT
    cd \"\$tmp\"
    tar --no-same-owner -mxf -
    printf '%s\n' '$pins' >runner.sha256
    sha256sum --quiet -c runner.sha256
    cd $base
    mv -Tn \"\$tmp\" $target
fi
cd $target
[[ \$(pwd -P) == $target && -O . && -z \$(find . -type l -print -quit) ]]
printf '%s\n' '$pins' | cmp - runner.sha256
sha256sum -c runner.sha256
"
