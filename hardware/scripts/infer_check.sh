#!/bin/bash
# Check engine outputs against the export references over an existing temporary session.
set -eo pipefail
[[ $# == 1 && $1 =~ ^trt-[0-9a-f]{16}$ ]] || exit 2
pkg=$1
set --
source "$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")/lio_connection.bash"
cd inference
files=(runtime.py check.bash)
id=$(sha256sum "${files[@]}" | sha256sum |cut -c1-16)
base=/home/unitree/Go2W-Parkour/inference/$pkg
sha256sum "${files[@]}" | lio_ssh "cd $base/runner-$id && sha256sum --quiet -c - && exec env -i PATH=/usr/bin:/bin LANG=C.UTF-8 bash check.bash"
