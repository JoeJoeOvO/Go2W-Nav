#!/bin/bash
# Default CheckMode or optional inventory.
set -eo pipefail
[[ $# == 0 || ( $# == 1 && ( $1 == --inventory || $1 == --ownership ) ) ]] || exit 2
inventory=${1:-}
srcfile=safety/authority.cpp
if [[ $inventory == --ownership ]]; then srcfile=safety/ownership.cpp; fi
set --
source "$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")/lio_connection.bash"
id=$(sha256sum "$srcfile" | cut -d' ' -f1)
{
echo "id=$id"
echo "inventory=$inventory"
cat <<'REMOTE'
set -euo pipefail
umask 077
ulimit -c 0
base=/home/unitree/Go2W-Parkour/standalone-v1
sdk="$base/authority-sdk-2.0.2"
lib="$sdk/thirdparty/lib/aarch64"
cd "$sdk"
[[ $PWD == "$(pwd -P)" && -O . ]]
[[ $(find . -type f | LC_ALL=C sort | xargs sha256sum | sha256sum | cut -d' ' -f1) == ee3e504223dba1ff4483bb60f4c4958fdfd7395db8107d8f138b6b3ddcdf85a7 ]]
[[ $(readlink "$lib/libddsc.so.0") == libddsc.so && $(readlink "$lib/libddscxx.so.0") == libddscxx.so ]]
dir="$base/authority-${id:0:16}"
mkdir -p "$dir"
cd "$dir"
[[ $PWD == "$(pwd -P)" && -O . ]]
export HOME=$PWD TMPDIR=$PWD
cat > authority.cpp <<'SRC'
REMOTE
cat "$srcfile"
cat <<'REMOTE'
SRC
echo "$id  authority.cpp" | sha256sum -c -
nice -n 10 timeout 90 g++ -std=c++17 -O0 -I"$sdk/include" -I"$sdk/thirdparty/include" \
  -I"$sdk/thirdparty/include/ddscxx" authority.cpp "$sdk/lib/aarch64/libunitree_sdk2.a" \
  -L"$lib" -lddscxx -lddsc -pthread -o authority
LD_LIBRARY_PATH="$lib" timeout -k 2 18 ./authority $inventory
REMOTE
} | lio_ssh 'exec env -i PATH=/usr/bin:/bin LANG=C.UTF-8 bash -s'
