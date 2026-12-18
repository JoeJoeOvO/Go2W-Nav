#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "$0")/env.bash"
source install/local_setup.bash </dev/null
nice -n 10 cmake -S . -B probe-build -DBUILD_TESTING=OFF
nice -n 10 cmake --build probe-build -j1
