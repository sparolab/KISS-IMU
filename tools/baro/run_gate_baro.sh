#!/bin/bash
# Run on BARO host: TEST gate runs inside one container (sspp-explore:noetic, GPU 3), sequential, each evaluated.
# usage: bash run_gate_baro.sh NAME [--set k=v ...]    e.g.  run_gate_baro.sh ws      |  run_gate_baro.sh raw warmstart.mode=off
# Results -> /data/Hogyun/kissimu/runs/test/<NAME>_robotN/{odometry.tum,eval.json,...}
set -u
NAME=$1; shift
C=~/Research/Hogyun/kissimu; D=/data/Hogyun/kissimu
for e in $(docker ps --format '{{.Names}}' | grep -i eunbyeol); do
  docker exec $e pgrep -fc "[m]arslab/main.py" >/dev/null 2>&1 && { echo "Eunbyeol sim running in $e: abort"; exit 3; }
done
sets=""; for s in "$@"; do sets="$sets --set $s"; done
docker run --rm --name kissimu-gate-$NAME --gpus device=3 --cpus 4 --user $(id -u):$(id -g) -e HOME=/tmp \
  -e PYTHONPATH=/pydeps:/kiss -e PYTHONUNBUFFERED=1 --log-driver none \
  -v $C/KISS-IMU/.pydeps38:/pydeps:ro -v $C/KISS-IMU:/kiss -v $C/lio_check:/tools:ro -v $D:$D \
  sspp-explore:noetic bash -c "
source /opt/ros/noetic/setup.bash; cd /kiss; mkdir -p $D/runs/test
for r in 1 2 3; do
  case \$r in 1) s=os1;; 2) s=avia;; 3) s=mid360;; esac
  out=$D/runs/test/${NAME}_robot\$r; [ -f \$out/eval.json ] && continue
  python3 tools/replay_bag.py configs/sim/\$s.yaml $D/data/aFG0YA_part0/prep_robot\$r.bag --out \$out $sets > \$out.log 2>&1
  python3 /tools/eval_traj.py $D/data/bags/anchor_run_aFG0YA_lio_0.bag robot\$r \$out/odometry.tum --json \$out/eval.json >> \$out.log 2>&1
  echo DONE ${NAME} robot\$r \$(python3 -c \"import json;d=json.load(open('\$out/eval.json'));i=json.load(open('\$out/info.json'));print('ATE %.3f final %.3f div %s handover %s'%(d['ate_rmse_m'],d['final_err_m'],d['diverged'],i.get('t_switch')))\" 2>&1 | tail -1)
done
echo GATE_END ${NAME}"
