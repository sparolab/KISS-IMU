#!/bin/bash
# BARO: robot2 DEV (Addendum C/E.1). Full 600 s from the true start, scored only on t >= 312.3 s with lio_1 GT.
# usage: bash run_dev_baro.sh NAME [--set k=v ...]   (NAME=fastlio scores the existing FAST-LIO DEV TUM)
set -u
NAME=$1; shift
C=~/Research/Hogyun/kissimu; D=/data/Hogyun/kissimu
for e in $(docker ps --format '{{.Names}}' | grep -i eunbyeol); do
  docker exec $e pgrep -fc "[m]arslab/main.py" >/dev/null 2>&1 && { echo "Eunbyeol sim running in $e: abort"; exit 3; }
done
sets=""; for s in "$@"; do sets="$sets --set $s"; done
docker run --rm --name kissimu-dev-$NAME --gpus device=3 --cpus ${CPUS:-4} --user $(id -u):$(id -g) -e HOME=/tmp \
  -e PYTHONPATH=/pydeps:/kiss -e PYTHONUNBUFFERED=1 --log-driver none \
  -v $C/KISS-IMU/.pydeps38:/pydeps:ro -v $C/KISS-IMU:/kiss -v $C/lio_check:/tools:ro -v $D:$D \
  sspp-explore:noetic bash -c "
source /opt/ros/noetic/setup.bash; cd /kiss
out=$D/runs/dev/${NAME}_robot2; mkdir -p \$out
if [ $NAME = fastlio ]; then cp $D/runs/dev/fastlio_robot2.tum \$out/odometry.tum
else python3 tools/replay_bag.py configs/sim/${CFG:-avia}.yaml $D/data/dev/prep_robot2.bag --out \$out $sets ${DEGRADE:+--degrade $DEGRADE} > \$out.log 2>&1; fi
awk '\$1 >= 312.3' \$out/odometry.tum > \$out/odometry_dev.tum
python3 /tools/eval_traj.py $D/data/bags/anchor_run_aFG0YA_lio_1.bag robot2 \$out/odometry_dev.tum --json \$out/eval_dev.json >> \$out.log 2>&1
echo DONE_DEV ${NAME} \$(python3 -c \"import json;d=json.load(open('\$out/eval_dev.json'));print('ATE %.3f final %.3f div %s dur %.0f'%(d['ate_rmse_m'],d['final_err_m'],d['diverged'],d['duration_s']))\" 2>&1 | tail -1)"
