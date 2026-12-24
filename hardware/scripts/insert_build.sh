#!/bin/bash
# Build-only. Neither load the library nor start a sensor or DDS node.
set -euo pipefail
[[ $# == 0 || ( $# == 1 && $1 =~ ^trt-[0-9a-f]{16}$ ) ]] || exit 2
trt_pkg=${1:-trt-c9820579c0360052}
set --
source "$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")/lio_connection.bash"
source ./scripts/flat_release.bash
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
env -i PYTHONPATH=$field PATH=/usr/bin:/bin LANG=C.UTF-8 /home/unitree/Go2W-Parkour/.venv/bin/python -Bus -c \
   'import runpy; runpy.run_path(\"$dest/flat.py\");print(\"verified adapter import only\")'
echo Verified $dest
" <control/stand/flat.py

# Install the detached launcher separately. Do not change existing flat packages.
lio_ssh "
set -euo pipefail
umask 077
test -x /usr/bin/tmux
mkdir -p $base/../logs/flat
cd $base
if ! test -d $entry; then
    tmp=\$(mktemp -d $base/.onboard.XXXXXXXX)
    cat >\$tmp/onboard.py
    printf '%s\\n' '$pins' >\$tmp/pins
    test \$(cat \$tmp/onboard.py \$tmp/pins | sha256sum | cut -c1-16) = $launcher
    mv -Tn \$tmp $entry
else
    cat >/dev/null
fi
test \"\$(realpath $entry)\" = $entry && test -O $entry || exit 3
test \$(cat $entry/onboard.py $entry/pins | sha256sum | cut -c1-16) = $launcher
echo Verified $entry/onboard.py
" <control/stand/onboard.py

# Publish only after all components and the detached launcher have verified.
# Never overwrite an unknown file, switch while a trial is live or start a trial.
# Stage a local binding, but publish it only after the remote shortcut is confirmed.
[[ ! -L loop.local && ( ! -e loop.local || ( -f loop.local && -O loop.local ) ) ]] || exit 3
binding=$(mktemp .loop.XXXXXXXX.local)
trap 'rm -f -- "$known" "$binding"' EXIT
printf '%s\n' "$trt_pkg" >"$binding"
shortcut_sha=$(flat_loop_script | sha256sum | cut -d' ' -f1)
flat_loop_script | lio_ssh "
set -euo pipefail
umask 077
cd /home/unitree/Go2W-Parkour
test \"\$(pwd -P)\" = /home/unitree/Go2W-Parkour && test -O . || exit 3
exec 9>>logs/flat/session.lock
flock -n 9 || { echo '机载任务运行中，固定入口未切换。' >&2; exit 3; }
if test -e loop.sh || test -L loop.sh; then
    test -f loop.sh && test -O loop.sh && test ! -L loop.sh &&
        test \"\$(sed -n '2p' loop.sh)\" = '# Managed by Go2W-Parkour insert_build' || exit 3
fi
tmp=\$(mktemp .loop.XXXXXXXX)
trap 'rm -f -- \"\$tmp\"' EXIT
cat >\"\$tmp\"
echo \"$shortcut_sha  \$tmp\" | sha256sum -c --quiet -
bash -n \"\$tmp\"
chmod 700 \"\$tmp\"
mv -Tf -- \"\$tmp\" loop.sh
echo 'Verified /home/unitree/Go2W-Parkour/loop.sh'
"
mv -Tf -- "$binding" loop.local
