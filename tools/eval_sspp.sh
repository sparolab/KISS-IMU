#!/bin/bash
# SKiD-SLAM++ lio_check/eval_traj.py (read-only, from its worktree) on a TUM, inside ros:noetic-perception
# (the evaluator reads GT from the raw ROS 1 bag with rosbag). usage: eval_sspp.sh ROBOT EST_TUM OUT_JSON [RAW_BAG]
set -eu
R=$1; EST=$(realpath "$2"); OUT=$(realpath -m "$3")
O=/home/hogyun2/research_ws/SKiD-SLAMpp/outputs/lio_check_20261217
RAW=${4:-$O/bags/anchor_run_aFG0YA_lio_0.bag}
TOOLS=/home/hogyun2/research_ws/SKiD-SLAMpp/wt_m3h/exploration/tools/lio_check
mkdir -p "$(dirname "$OUT")"
docker run --rm --name kissimu-eval-$$ --cpuset-cpus 19 --user $(id -u):$(id -g) \
  -v $TOOLS:/tools:ro -v $O:$O:ro -v "$(dirname "$EST")":/est:ro -v "$(dirname "$OUT")":/out \
  ros:noetic-perception bash -c "source /opt/ros/noetic/setup.bash && nice -n 19 python3 /tools/eval_traj.py $RAW $R /est/$(basename "$EST") --json /out/$(basename "$OUT")" | tail -3
