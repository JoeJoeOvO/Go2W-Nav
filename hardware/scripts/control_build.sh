#!/usr/bin/env bash
# No device activity. Install a content-addressed build only after checks.
set -euo pipefail
[[ $# == 0 || ( $# == 1 && ( $1 == field-build || $1 == field-path ) ) ]] || exit 2
kind=${1:-field-build}
set --
here_dir=$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")
cd -- "$here_dir/.."
source ./scripts/bundle.bash
files=(control/{controller.py,verify.bash,model.py,stream.py,parking.py}
       control/lowlevel/{condition,draft,bounds}.py safety/guard.py perception/frames.py
       inference/{runtime,observations,sequence}.py localization/probe.cpp
       occ_onboard/{CMakeLists.txt,recorder.hpp,run.bash})
artifacts=occ_onboard/build/occ_record
manifest=$(bundle_sha256 "${files[@]}" | LC_ALL=C sort)
id=$(printf '%s\n' "$manifest" | sha256sum | cut -c1-16)
base=/home/unitree/Go2W-Parkour/standalone-v1
stage="$base/control-$id"
if [[ $kind == field-path ]]; then
    printf '%s\n' "$stage"
    exit 0
fi
source "$here_dir/lio_connection.bash"
bundle_tar "${files[@]}" | lio_ssh "
set -euo pipefail
umask 077
ulimit -c 0
cd $base
test \"\$(pwd -P)\" = $base && test -O . || exit 3
# Share the original sensor lock with earlier deployments on this device.
test -d localization/run && test ! -L localization/run
test ! -L localization/run/shadow.lock
if ! test -e localization/run/shadow.lock; then
    (set -C; : >localization/run/shadow.lock)
fi
test -f localization/run/shadow.lock && test -O localization/run/shadow.lock || exit 3
if test -d $stage; then
    cat >/dev/null
else
    tmp=\$(mktemp -d $base/.control.XXXXXXXX)
    trap 'if [[ -d \$tmp && -O \$tmp && ! -L \$tmp ]]; then rm -rf -- \"\$tmp\"; fi' EXIT
    cd \"\$tmp\"
    tar --no-same-permissions -mxf -
    printf '%s\n' '$manifest' >sources.sha256
    sha256sum --quiet -c sources.sha256
    env -i HOME=\"\$tmp\" TMPDIR=\"\$tmp\" PATH=/usr/bin:/bin LANG=C.UTF-8 \
        CUDA_CACHE_DISABLE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
        nice -n 10 timeout -k 5 360 bash control/verify.bash $kind
    sha256sum --quiet -c sources.sha256
    sha256sum $artifacts >build.sha256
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
