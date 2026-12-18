#!/bin/bash
# BARO: KISS-IMU variants + FAST-LIO (recorded) on one record_anymal.sh bag, scored on the bag's own GT (/gazebo/model_states).
# usage: run_anymal_bag.sh BAGDIR NAME:CFG[:--set k=v ...] ...   e.g. v0:avia  leg:avia_leg:leg.sigma=0.15,leg.spread_gain=0.0
# BAGDIR must hold anymal_full.bag, prep.bag (+ .start) and leg.csv (tools/legged/leg_odometry.py --point 0.25,0,0.45).
set -u
B=$1; shift
C=~/Research/Hogyun/kissimu; D=/data/Hogyun/kissimu
for e in $(docker ps --format '{{.Names}}' | grep -i eunbyeol); do
  docker exec $e pgrep -fc "[m]arslab/main.py" >/dev/null 2>&1 && { echo "Eunbyeol sim running: abort"; exit 3; }
done
specs="$*"
docker run --rm --name kissimu-bag-$(basename $B)-$$ --gpus device=3 --cpus ${CPUS:-6} --user $(id -u):$(id -g) -e HOME=/tmp \
  -e PYTHONPATH=/pydeps:/kiss -e PYTHONUNBUFFERED=1 --log-driver none \
  -v $C/KISS-IMU/.pydeps38:/pydeps:ro -v $C/KISS-IMU:/kiss -v $C/lio_check:/tools:ro -v $D:$D \
  sspp-explore:noetic bash -c '
source /opt/ros/noetic/setup.bash; cd /kiss; B='$B'
score() { python3 /tools/eval_traj.py $B/anymal_full.bag robot2 $1/odometry.tum --json $1/eval.json >> $1.log 2>&1
  echo DONE $(basename $1) $(python3 -c "import json;d=json.load(open(\"$1/eval.json\"));print(\"ATE %.3f final %.3f div %s dur %.0f\"%(d[\"ate_rmse_m\"],d[\"final_err_m\"],d[\"diverged\"],d[\"duration_s\"]))" 2>&1 | tail -1); }
for s in '"$specs"'; do (
  n=${s%%:*}; r=${s#*:}; cfg=${r%%:*}; sets=""; [ "$r" != "$cfg" ] && sets="--set ${r#*:}" && sets=${sets//,/ }
  out=$B/kiss_$n; mkdir -p $out; leg=""; grep -q "^leg:" configs/sim/$cfg.yaml && leg="--leg $B/leg.csv"
  python3 tools/replay_bag.py configs/sim/$cfg.yaml $B/prep.bag --out $out $leg $sets > $out.log 2>&1; score $out ) & done
( out=$B/fastlio; mkdir -p $out; python3 -c "
import rosbag
f=open(\"$out/odometry.tum\",\"w\")
for _,m,_ in rosbag.Bag(\"$B/anymal_full.bag\").read_messages([\"/robot2/fastlio/odometry\"]):
    p,q=m.pose.pose.position,m.pose.pose.orientation; f.write(\"%.6f %f %f %f %f %f %f %f\n\"%(m.header.stamp.to_sec(),p.x,p.y,p.z,q.x,q.y,q.z,q.w))
"; score $out ) &
wait'
