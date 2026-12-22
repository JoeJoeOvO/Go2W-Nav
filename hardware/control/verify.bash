#!/usr/bin/env bash
set -euo pipefail
root=/home/unitree/Go2W-Parkour
base=$root/standalone-v1
sdk=$base/authority-sdk-2.0.2
[[ $PWD == "$base"/.control.???????? && $PWD == "$(pwd -P)" && -O . ]]
[[ $(uname -m) == aarch64 && ! -L $sdk ]]
(
    cd "$sdk"
    [[ $PWD == "$(pwd -P)" && -O . ]]
    [[ $(find . -type f | LC_ALL=C sort | xargs sha256sum | sha256sum | cut -d' ' -f1) == ee3e504223dba1ff4483bb60f4c4958fdfd7395db8107d8f138b6b3ddcdf85a7 ]]
    lib=thirdparty/lib/aarch64
    [[ $(readlink "$lib/libddsc.so.0") == libddsc.so && $(readlink "$lib/libddscxx.so.0") == libddscxx.so ]]
)
[[ ${1:-} == field-build ]]
here=$PWD
set +u
source "$base/localization/env.bash"
source install/local_setup.bash </dev/null
cmake -S "$here/occ_onboard" -B "$here/occ_onboard/build" -DBUILD_TESTING=OFF
cmake --build "$here/occ_onboard/build" -j1
