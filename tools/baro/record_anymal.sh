#!/bin/bash
# Inside kissimu-solo, beside solo_live.sh: full robot2 recording for the leg-odometry track (Addendum G).
# usage: record_anymal.sh OUTDIR SLOT   (waits for OUTDIR/LAST_RUN_<SLOT>, records until the ROS master is gone)
OUT=$1; SLOT=$2
exec 9> $OUT/.record.lock
flock -n 9 || { echo "another recorder holds $OUT/.record.lock: exit"; exit 1; }   # one writer per bag
until [ -s $OUT/LAST_RUN_$SLOT ]; do sleep 1; done
set +u; source /opt/ros/noetic/setup.bash
export ROS_MASTER_URI=http://127.0.0.1:$((14611 + 10 * SLOT)) ROS_IP=127.0.0.1
until rostopic list >/dev/null 2>&1; do sleep 1; done
exec nice -n 19 rosbag record -q --lz4 -O $OUT/anymal_full.bag /tf_static /gazebo/model_states \
  /robot2/velodyne_points /robot2/imu/data /robot2/joint_states /robot2/tbai/state \
  /robot2/fastlio/odometry /robot2/fastlio/points /robot2/fastlio/imu /robot2/lio_core/odometry /robot2/lio_core/odometry_fl /holistic_fusion/est_odometry_world_imu /robot2/state_estimation
