#!/bin/bash
# Holistic Fusion sidecar for a live SKiD sim (backend fastlio_hf). Run inside the kissimu-hf container (host network).
# usage: run_hf_live.sh SLOT OUTDIR [ROBOT=robot2]
# Inputs: /<robot>/imu/data, /<robot>/lio_core/odometry_fl (FAST-LIO, remapped by lio_backend.launch fastlio_hf).
# Output: /holistic_fusion/est_odometry_world_imu, consumed by hf_relay.py in the sim (-> /<robot>/lio_core/odometry).
# Static TFs (robot2 sim): base -> imu = LiDAR = FAST-LIO body at (0.25, 0, 0.45), identity rotation. No leg term.
set -u
SLOT=$1; OUT=$2; ROBOT=${3:-robot2}
mkdir -p "$OUT"
set +u; source /opt/ros/noetic/setup.bash; source /hf_ws/devel/setup.bash; set -u
export ROS_MASTER_URI=http://127.0.0.1:$((14611 + 10 * SLOT)) ROS_IP=127.0.0.1 ROS_HOME=$OUT/ros_home
until rostopic list 2>/dev/null | grep -q "^/$ROBOT/imu/data$"; do sleep 2; done
rosrun tf2_ros static_transform_publisher 0.25 0 0.45 0 0 0 hf_base hf_imu __name:=hf_tf_bi > /dev/null 2>&1 &
rosrun tf2_ros static_transform_publisher 0 0 0 0 0 0 hf_imu hf_lidar __name:=hf_tf_il > /dev/null 2>&1 &
exec roslaunch anymal_estimator_graph anymal_estimator_graph.launch using_gnss_unary:=false \
  imu_topic_name:=/$ROBOT/imu/data lidar_odometry_topic_name:=/$ROBOT/lio_core/odometry_fl \
  using_legged_velocity_unary:=false \
  anymal_traj_alignment_param_file:=/kiss/tools/legged/hf/anymal_sim_overrides.yaml \
  logging_dir_location:=$OUT/hf_log > "$OUT/hf.log" 2>&1
