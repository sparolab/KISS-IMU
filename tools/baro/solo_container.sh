#!/bin/bash
# BARO: dev container for SKiD-SLAM++ (our own clone ~/Research/Hogyun/kissimu/dev/SKiD-SLAM, branch kissimu-dev,
# submodules from GitHub) + KISS-IMU. usage: bash solo_container.sh create|build
set -eu
R=~/Research/Hogyun/kissimu/solo; WT=/dev_src/SKiD-SLAM; N=kissimu-solo
case $1 in
create)
  docker run -d --name $N --network host --cpus 8 --log-driver none --user $(id -u):$(id -g) -e HOME=/tmp \
    -v ~/Research/Hogyun/kissimu/dev/SKiD-SLAM:$WT -v ~/Research/Hogyun/kissimu/KISS-IMU:/kiss -v ~/Research/Hogyun/kissimu/dev/ws:/sspp_ws -v $R/tbai_env:/tmp/tbai_env -v $R/assets:/skid_assets:ro \
    -v $R/aede_mesh:/aede_mesh:ro -v $R/wt_solo/exploration/envs/common/ros1/skid_hardware/generated:/anymal_generated:ro\
    -v /data/Hogyun/kissimu/solo_out:/sspp_outputs -v $R:/solo:ro sspp-explore:noetic sleep infinity ;;
build)
    docker exec $N bash -c "
git config --global --add safe.directory '*'
export SSPP_WS=/sspp_ws SSPP_AEDE_ASSETS=/aede_mesh SSPP_ANYMAL_C_GENERATED=/anymal_generated
source /opt/ros/noetic/setup.bash; cd $WT/exploration && bash scripts/setup.sh --env campus-ros1 2>&1 | tail -8
cd /sspp_ws && SKID_MERGE_NODE=ON nice -n 10 catkin build -j6 --no-status 2>&1 | tail -15" ;;
esac
