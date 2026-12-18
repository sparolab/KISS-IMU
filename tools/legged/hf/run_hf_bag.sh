#!/bin/bash
# FAST-LIO + leg velocity + IMU through Holistic Fusion (anymal_estimator_graph), replayed from a recorded bag.
# Run inside the kissimu-hf container. usage: run_hf_bag.sh BAG LEG_ODOM_BAG|none OUTDIR [PORT] [RATE]
# Static TFs (robot2 sim): base -> imu = LiDAR = FAST-LIO body at (0.25, 0, 0.45), identity rotation.
set -u
BAG=$1; LEG=$2; OUT=$3; PORT=${4:-15911}; RATE=${5:-1.0}
mkdir -p "$OUT"
set +u; source /opt/ros/noetic/setup.bash; source /hf_ws/devel/setup.bash; set -u
export ROS_MASTER_URI=http://localhost:$PORT ROS_HOME=$OUT/ros_home
roscore -p $PORT > "$OUT/roscore.log" 2>&1 & RC=$!
sleep 4; rosparam set use_sim_time true
rosrun tf2_ros static_transform_publisher 0.25 0 0.45 0 0 0 hf_base hf_imu __name:=tf_bi > /dev/null 2>&1 & T1=$!
rosrun tf2_ros static_transform_publisher 0 0 0 0 0 0 hf_imu hf_lidar __name:=tf_il > /dev/null 2>&1 & T2=$!
G=$(rospack find anymal_estimator_graph)/config
roslaunch anymal_estimator_graph anymal_estimator_graph.launch using_gnss_unary:=false \
  imu_topic_name:=/robot2/imu/data lidar_odometry_topic_name:=/robot2/fastlio/odometry \
  legged_odometry_odom_topic_name:=/leg/odometry using_legged_velocity_unary:=${USE_LEG:-true} \
  anymal_traj_alignment_param_file:=/kiss/tools/legged/hf/anymal_sim_overrides.yaml \
  logging_dir_location:=$OUT/hf_log > "$OUT/hf.log" 2>&1 & HF=$!
sleep 8
rosbag record -O "$OUT/hf_out.bag" /holistic_fusion/est_odometry_world_imu /holistic_fusion/opt_odometry_world_imu > /dev/null 2>&1 & REC=$!
sleep 2
LEGBAG=""; [ "$LEG" != none ] && LEGBAG="$LEG"
rosbag play --clock -q -r $RATE "$BAG" $LEGBAG --topics /robot2/imu/data /robot2/fastlio/odometry /leg/odometry > "$OUT/play.log" 2>&1
sleep 5
kill -INT $REC; sleep 3; kill -INT $HF; sleep 5
kill $T1 $T2 $RC 2>/dev/null; wait 2>/dev/null
echo HF_DONE "$OUT"
