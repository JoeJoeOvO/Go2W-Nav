#!/bin/bash
set -euo pipefail
base=/home/unitree/Go2W-Parkour/standalone-v1
sdk=$base/authority-sdk-2.0.2
[[ $PWD == "$base"/.insert.???????? && $PWD == "$(pwd -P)" && -O . && ! -L $sdk ]]
(
    cd "$sdk"
    [[ $PWD == "$(pwd -P)" && -O . ]]
    [[ $(find . -type f | LC_ALL=C sort | xargs sha256sum | sha256sum | cut -d' ' -f1) == ee3e504223dba1ff4483bb60f4c4958fdfd7395db8107d8f138b6b3ddcdf85a7 ]]
    lib=thirdparty/lib/aarch64
    [[ $(readlink "$lib/libddsc.so.0") == libddsc.so && $(readlink "$lib/libddscxx.so.0") == libddscxx.so ]]
)
lib="$sdk/thirdparty/lib/aarch64"
flags=(-std=c++17 -O1 -pthread -I"$sdk/include" -I"$sdk/thirdparty/include" -I"$sdk/thirdparty/include/ddscxx")
g++ "${flags[@]}" stand/check_feedback.cpp -o check_feedback
./check_feedback
rm -- check_feedback
g++ "${flags[@]}" -DGO2W_INSERT -fPIC -shared -Wl,-z,defs,-z,now,-z,relro stand/trial.cpp \
    "$sdk/lib/aarch64/libunitree_sdk2.a" -L"$lib" -Wl,-rpath,"$lib" -lddscxx -lddsc -o slot.so
nm -D slot.so | grep ' T slot_'
g++ "${flags[@]}" -fsyntax-only stand/trial.cpp
sha256sum slot.so >slot.sha256
