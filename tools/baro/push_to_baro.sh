#!/bin/bash
# Mirror everything the KISS-IMU gate needs to BARO (read-only sources; low priority on cores 16-17).
# code/env -> ~/Research/Hogyun/kissimu (exec mount), data/results -> /data/Hogyun/kissimu (HDD, noexec)
set -e
H=baro-ts; RC=Research/Hogyun/kissimu; RD=/data/Hogyun/kissimu
L=~/research_ws/SKiD-SLAMpp/outputs/lio_check_20261217
LOW="taskset -c 16-17 nice -n 19 ionice -c3"
ssh $H "mkdir -p ~/$RC/{KISS-IMU,lio_check,sspp_outputs/lio_check_20261217/build} $RD/{data/aFG0YA_part0,data/bags,runs}"
echo "[1/5] image"; $LOW docker save sspp-explore:noetic | ssh $H docker load
echo "[2/5] code"; $LOW rsync -a --exclude runs --exclude .git ~/research_ws/KISS-IMU/ $H:$RC/KISS-IMU/
$LOW rsync -a ~/research_ws/SKiD-SLAMpp/wt_m3h/exploration/tools/lio_check/ $H:$RC/lio_check/
echo "[3/5] data"; $LOW rsync -a $L/aFG0YA_part0/prep_robot?.bag* $L/aFG0YA_part0/fastlio_robot?.tum* $H:$RD/data/aFG0YA_part0/
$LOW rsync -a $L/bags/anchor_run_aFG0YA_lio_0.bag $L/bags/anchor_run_aFG0YA_lio_1.bag $H:$RD/data/bags/
echo "[4/5] fastlio build"; $LOW rsync -a $L/build/ws $H:$RC/sspp_outputs/lio_check_20261217/build/
echo "[5/5] verify"; ssh $H "docker images sspp-explore:noetic --format '{{.Size}}'; du -sh ~/$RC/* $RD/data/*"
echo PUSH_DONE
