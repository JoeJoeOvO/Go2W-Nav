#!/bin/bash
# Build-only. Neither load the library nor start a sensor or DDS node.
set -euo pipefail
[[ $# == 0 || ( $# == 1 && $1 =~ ^trt-[0-9a-f]{16}$ ) ]] || exit 2
trt_pkg=${1:-trt-498f8165633b76d4}
set --
source "$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")/lio_connection.bash"
files=(stand/{trial.cpp,gate.hpp,cycle.hpp,planner.hpp,insert_api.hpp,insert_build.bash,fixture.hpp,check_feedback.cpp} damping/gate.hpp handoff/session.hpp)
field=$(bash scripts/control_build.sh field-path)
[[ $field =~ ^/home/unitree/Go2W-Parkour/standalone-v1/control-[a-f0-9]{16}$ ]] || exit 2
infer=/home/unitree/Go2W-Parkour/inference/$trt_pkg
manifest=$(bundle_sha256 "${files[@]}" | LC_ALL=C sort)
id=$(printf '%s\n' "$manifest" | sha256sum | cut -c1-16)
base=/home/unitree/Go2W-Parkour/standalone-v1
stage=$base/insert-$id
bundle_tar "${files[@]}" | lio_ssh "
set -euo pipefail
cd $base
umask 077
ulimit -c 0
test \"\$(pwd -P)\" = $base && test -O . || exit 2
if test -d $stage; then
    cat >/dev/null
else
    tmp=\$(mktemp -d $base/.insert.XXXXXXXX)
    cd \"\$tmp\"
    tar --no-same-permissions -mxf -
    printf '%s\n' '$manifest' >sources.sha256
    sha256sum --quiet -c sources.sha256
    env -i HOME=\$tmp TMPDIR=\$tmp PATH=/usr/bin:/bin LANG=C.UTF-8 nice -n 10 timeout -k 5 180 bash stand/insert_build.bash
    cd $base
    mv -Tn \"\$tmp\" $stage
fi
cd $stage
test \"\$(pwd -P)\" = $stage && test -O . && test -z \"\$(find . -type l -print -quit)\" || exit 3
printf '%s\n' '$manifest' | cmp - sources.sha256
sha256sum --quiet -c sources.sha256
sha256sum -c slot.sha256
echo Verified $stage
cat slot.sha256
"
adapter=$(sha256sum control/stand/flat.py | cut -d' ' -f1)
dest=$base/flat-${id}-${adapter:0:16}-${field##*-}-${trt_pkg#trt-}
lio_ssh "
set -euo pipefail
umask 077
test -d $infer && test ! -L $infer && test -O $infer && test \"\$(realpath $infer)\" = $infer
test trt-\$(cat $infer/package.sha256 $infer/build.bash | sha256sum | cut -c1-16) = $trt_pkg
(cd $infer && sha256sum --quiet -c package.sha256 && sha256sum --quiet -c engines.sha256)
cd $field
test control-\$(sha256sum sources.sha256 | cut -c1-16) = ${field##*/}
sha256sum --quiet -c sources.sha256
sha256sum --quiet -c build.sha256
if ! test -d $dest; then
    mkdir $dest
    cat >$dest/flat.py
    printf '%s\\n' '$field' '$stage' '$infer' >$dest/components
else
    cat >/dev/null
fi
test \"\$(realpath $dest)\" = $dest
printf '%s\\n' '$field' '$stage' '$infer' | cmp - $dest/components
echo '$adapter  $dest/flat.py' | sha256sum -c -
env -i PATH=/usr/bin:/bin LANG=C.UTF-8 /home/unitree/Go2W-Parkour/.venv/bin/python -Bus -c \
   'import runpy; runpy.run_path(\"$dest/flat.py\");print(\"verified adapter import only\")'
echo Verified $dest
" <control/stand/flat.py
