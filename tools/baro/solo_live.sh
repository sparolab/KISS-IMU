#!/bin/bash
# Inside kissimu-solo: one solo robot on Campus with a chosen LIO backend + LIGHT recording (odometry + GT).
# usage: solo_live.sh ROBOT(robot1|2|3) BACKEND(gt|fastlio|kissimu) TAG [STOP_S] [SEED]
set -u
ROBOT=$1; BK=$2; TAG=$3; STOP_S=${4:-300}; SEED=${5:-211}
SLOT=${SLOT:-40}; DISP=${DISP:-:140}
OUT=/sspp_outputs/live/$TAG; mkdir -p $OUT; exec >>$OUT/solo_live.log 2>&1
echo "[$(date +%T)] robot=$ROBOT backend=$BK seed=$SEED stop=$STOP_S commit=$(git -C /dev_src/SKiD-SLAM rev-parse --short HEAD)"
[ -e /tmp/.X11-unix/X${DISP#:} ] || { (Xvfb $DISP -screen 0 1280x720x24 >/dev/null 2>&1 &); sleep 2; }
set +u; source /opt/ros/noetic/setup.bash; source /sspp_ws/devel/setup.bash; set -u
cd /dev_src/SKiD-SLAM/exploration
N=${ROBOT: -1}
export SKID_WS=/sspp_ws SKID_OUTPUTS=$OUT SKID_SLOT=$SLOT SKID_DISPLAY=$DISP SKID_SOLO=$ROBOT
export SKID_CONFIG=sspp T=10000 DLIM=10000 STOP=$STOP_S SKID_SIM_RTF_MAX=0.2
export SKID_GAZEBO_SEED=$SEED SKID_WHOLE_TEAM_RENDEZVOUS=true SKID_GB_COOP=on SKID_LIO_BACKEND=gt
export SKID_R${N}_LIO_BACKEND=$BK KISS_IMU_ROOT=/kiss SKID_KISSIMU_OUT=$OUT/kissimu
export SKID_TBAI_ENV=/tmp/tbai_env SKID_RERUN=false SKID_RVIZ=false SKID_GAZEBO_GUI=false
export SKID_COOP_CBBA=on SKID_COOP_KEEP=on SKID_COOP_ROUTE_GATE=on SKID_COOP_MAPDUMP=on SKID_MASK_TEAMMATES=on
export SKID_COOP_NO_EXHAUSTED_PIN=on SKID_TBAI_TWIST=on SKID_WHOLE_TEAM_WAIT=explore SKID_ROBOT_GRAPH_NOISE=marginal
export SKID_ART_GOAL_FIX=on SKID_ART_LOG_GOAL_CHECK=true SKID_ART_REFUSAL_DUMP_S=10 SKID_COOP_WAY_PROGRESS=on
bash /kiss/tools/baro/record_anymal.sh $OUT $SLOT > $OUT/record.log 2>&1 &   # full robot2 topics + GT
REC=$!
bash scripts/run_scene.sh
rc=$?
echo "[$(date +%T)] run_scene exit $rc run=$(cat $OUT/LAST_RUN_$SLOT 2>/dev/null)"
kill -INT $REC 2>/dev/null; wait $REC 2>/dev/null   # close the bag (rosbag record does not exit when the master goes)
echo "[$(date +%T)] recorder closed: $(ls $OUT/anymal_full.bag* 2>/dev/null)"
