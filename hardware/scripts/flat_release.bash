# One release calculation for installation and launch. Source from hardware/.
# Keep this byte-for-byte compatible with packages already installed on Orin.
[[ $trt_pkg =~ ^trt-[0-9a-f]{16}$ ]] || exit 2
files=(stand/{trial.cpp,gate.hpp,cycle.hpp,planner.hpp,remote.hpp,insert_api.hpp,insert_build.bash,fixture.hpp,check_feedback.cpp} damping/gate.hpp handoff/session.hpp)
field=$(bash scripts/control_build.sh field-path)
[[ $field =~ ^/home/unitree/Go2W-Parkour/standalone-v1/control-[a-f0-9]{16}$ ]] || exit 2
infer=/home/unitree/Go2W-Parkour/inference/$trt_pkg
manifest=$(bundle_sha256 "${files[@]}" | LC_ALL=C sort)
id=$(printf '%s\n' "$manifest" | sha256sum | cut -c1-16)
base=/home/unitree/Go2W-Parkour/standalone-v1
stage=$base/insert-$id
adapter=$(sha256sum control/stand/flat.py | cut -d' ' -f1)
dest=$base/flat-${id}-${adapter:0:16}-${field##*-}-${trt_pkg#trt-}
pins=$(printf '%s\n' "${dest##*/}" "$adapter" "$host" "$lidar")
launcher=$(cat control/stand/onboard.py <(printf '%s\n' "$pins") | sha256sum | cut -c1-16)
entry=$base/onboard-$launcher

# Same command on an existing Orin via SSH and in a new installation's loop.sh.
flat_loop_script() {
    echo '#!/bin/bash'
    echo '# Managed by Go2W-Parkour insert_build'
    echo "app=$entry"
    cat <<'BODY'
set -euo pipefail
root=/home/unitree/Go2W-Parkour
case "$#" in
    0) set -- remote-rise-loop --zero-crc-session ;;
    2) [[ ( $1 == status || $1 == finish-loop ) && $2 =~ ^[0-9a-f]{16}$ ]] || exit 2 ;;
    *) exit 2 ;;
esac
if [[ ! -d $app || ! -O $app || $(realpath "$app") != "$app" ||
      ! -f $app/onboard.py || -L $app/onboard.py || ! -f $app/pins || -L $app/pins ]]; then
    echo "未找到对应的机载版本，请先核对安装。未启动。" >&2
    exit 3
fi
actual=$(cat "$app/onboard.py" "$app/pins" | sha256sum | cut -c1-16)
[[ $app == "$root/standalone-v1/onboard-$actual" ]] || { echo "机载版本校验失败。" >&2; exit 3; }
exec "$root/.venv/bin/python" -IBu "$app/onboard.py" "$@"
BODY
}
