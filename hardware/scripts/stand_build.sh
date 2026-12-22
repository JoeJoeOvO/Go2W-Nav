#!/usr/bin/env bash
# No mode, network or device options. Install a content-addressed build only after checks.
set -euo pipefail
[[ $# == 0 ]] || exit 2
source "$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")/lio_connection.bash"
files=(stand/{trial.cpp,gate.hpp,cycle.hpp,fixture.hpp,check.cpp,build.bash} damping/gate.hpp handoff/session.hpp)
manifest=$(bundle_sha256 "${files[@]}" | LC_ALL=C sort)
id=$(printf '%s\n' "$manifest" | sha256sum | cut -c1-16)
base=/home/unitree/Go2W-Parkour/standalone-v1
stage="$base/stand-$id"
bundle_tar "${files[@]}" | lio_ssh "
set -euo pipefail
umask 077
ulimit -c 0
cd $base
test \"\$(pwd -P)\" = $base && test -O . || exit 3
if test -d $stage; then
    cat >/dev/null
else
    tmp=\$(mktemp -d $base/.stand.XXXXXXXX)
    echo Staging \$tmp
    cd \"\$tmp\"
    tar --no-same-permissions -mxf -
    printf '%s\n' '$manifest' >sources.sha256
    sha256sum --quiet -c sources.sha256
    env -i HOME=\"\$tmp\" TMPDIR=\"\$tmp\" PATH=/usr/bin:/bin LANG=C.UTF-8 \
        CUDA_CACHE_DISABLE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
        nice -n 10 timeout -k 5 240 bash stand/build.bash
    sha256sum --quiet -c sources.sha256
    cd $base
    mv -Tn -- \"\$tmp\" $stage
fi
cd $stage
test \"\$(pwd -P)\" = $stage && test -O . && test -z \"\$(find . -type l -print -quit)\" || exit 4
printf '%s\n' '$manifest' | cmp - sources.sha256
sha256sum --quiet -c sources.sha256
sha256sum -c build.sha256
echo 'Verified $stage'
cat build.sha256
"
