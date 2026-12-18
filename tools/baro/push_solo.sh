#!/bin/bash
# Mirror SKiD-SLAM++'s tested solo-ANYmal setup (wt_solo, already set up + patched) to BARO, read-only sources.
set -e
H=baro-ts; R=Research/Hogyun/kissimu/solo; P=~/research_ws/SKiD-SLAMpp
LOW="taskset -c 16-17 nice -n 19 ionice -c3"
ssh $H "mkdir -p ~/$R/aede_mesh ~/$R/assets ~/$R/tbai_env /data/Hogyun/kissimu/solo_out"
echo "[1/4] wt_solo"; $LOW rsync -a --exclude .git $P/wt_solo/ $H:$R/wt_solo/
echo "[2/4] aede mesh"; $LOW rsync -aL $P/wt_exploration/exploration/thirdparty/aede/src/vehicle_simulator/mesh/ $H:$R/aede_mesh/
echo "[3/4] assets"; $LOW rsync -a ~/coauthor_ws/Hexplore/hexplore_assets/ $H:$R/assets/
echo "[4/4] tbai_env"; $LOW rsync -a $P/env/tbai_env/ $H:$R/tbai_env/
$LOW rsync -a $P/outputs/lio_check_20261217/record_lio.sh $P/outputs/handoff_parts/anymal_tools/solo_run.sh $H:$R/
ssh $H "du -sh ~/$R/*"; echo PUSH_SOLO_DONE
