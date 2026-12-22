#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "$0")/env.bash"
deps="$W/../third_party"
(cd "$deps" && sha256sum --quiet -c sources.sha256)
if [[ ! -d src ]]; then
    mkdir src
    cp -R "$deps"/{unitree_go,livox_ros_driver2,fast_lio} src/
    cp -R "$deps/tree" src/fast_lio/include/ikd-Tree
    mkdir -p src/fast_lio/{Log,PCD,config,launch,rviz}
    # Apply Foxy compatibility only to the project build tree, keeping upstream intact.
    sed -i -e 's/-std=c++17 -O3/-std=c++17 -O2/' \
        -e 's/find_package(pcl_ros REQUIRED)/find_package(tf2_ros REQUIRED)\nfind_package(tf2_msgs REQUIRED)/' \
        -e 's/^  pcl_ros$/  tf2_ros\n  tf2_msgs/' \
        -e 's/COMPONENTS common io)/COMPONENTS common io filters)/' src/fast_lio/CMakeLists.txt
    sed -i 's@<depend>pcl_ros</depend>@<depend>tf2_ros</depend>\n  <depend>tf2_msgs</depend>@' src/fast_lio/package.xml
    sed -i 's/Trigger::Request::ConstSharedPtr req/Trigger::Request::SharedPtr req/' src/fast_lio/src/laserMapping.cpp
    find src -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > source.sha256
fi
sha256sum -c --quiet source.sha256
nice -n 10 colcon build --base-paths src/fast_lio src/livox_ros_driver2 src/unitree_go --executor sequential \
    --cmake-args -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS_RELEASE="-O2 -DNDEBUG" -DBUILD_TESTING=OFF
