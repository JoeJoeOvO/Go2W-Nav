#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "$0")/env.bash"
D="$W/../third_party/dds"
(cd "$D" && sha256sum -c SHA256SUMS)
mkdir -p dds
cd dds
for archive in "$D"/*.tar.gz; do
    tar -xmf "$archive" --no-same-owner --no-same-permissions
done
prefix="$W/dds/install"
nice -n 10 cmake -S cyclonedds-0.10.2 -B cyclone-build -DCMAKE_INSTALL_PREFIX="$prefix" \
    -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_BUILD_TYPE=Release -DBUILD_EXAMPLES=OFF -DBUILD_TESTING=OFF \
    -DENABLE_LTO=OFF -DBUILD_DDSPERF=OFF -DENABLE_SHM=OFF -DBUILD_IDLC=OFF -DENABLE_SECURITY=OFF
nice -n 10 cmake --build cyclone-build --target install -j2
export CMAKE_PREFIX_PATH="$prefix:${CMAKE_PREFIX_PATH:-}" LD_LIBRARY_PATH="$prefix/lib:${LD_LIBRARY_PATH:-}"
# Foxy rmw uses its legacy sertopic headers and CycloneDDS's compatibility ABI.
# Preserve the Foxy search order. Link and load only the private 0.10.2 library.
nice -n 10 cmake -S rmw_cyclonedds-0.7.11/rmw_cyclonedds_cpp -B rmw-build \
    -DCMAKE_INSTALL_PREFIX="$prefix" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
    -DCycloneDDS_DIR="$prefix/lib/cmake/CycloneDDS"
grep -F -- "-isystem /opt/ros/foxy/include -isystem $prefix/include" rmw-build/CMakeFiles/rmw_cyclonedds_cpp.dir/flags.make
nice -n 10 cmake --build rmw-build --target install -j2
test -f "$prefix/lib/librmw_cyclonedds_cpp.so"
ldd "$prefix/lib/librmw_cyclonedds_cpp.so" | grep -F "libddsc.so.0 => $prefix/lib/"
