# KISS-IMU ROS integration + SKiD-SLAM++ odometry gate: handoff (2026-12-18)

Owner: Hogyun Kim. Hand-off from Claude (IDEA Manager session) to Codex until ~2026-12-22.

## Goal
1. Add ROS 1 / ROS 2 wrappers (`kiss_imu_ros1/`, `kiss_imu_ros2/`) to sparolab/KISS-IMU.
2. Decide, by a pre-declared gate, whether KISS-IMU replaces FAST-LIO as SKiD-SLAM++ odometry, for all robots or
   per robot (Hogyun: robots need not share one LIO; legged-only swap is acceptable).

## Repo state
- Local repo `~/research_ws/KISS-IMU`, branch `ros-wrappers` (from `main`). **Nothing pushed. Do not push without
  Hogyun's OK.** Commits authored `Hogyun Kim <hg.kim@inha.edu>`; no AI attribution lines in commits/PRs.
- Done:
  - `kiss_imu/online/`: streaming core.
    - `stream.py` holds ImuBuffer and LiveSequence.
    - `io_stream.py` holds StreamingIOModule (causal corrected-IMU windows).
    - `odometry.py` holds OnlineKissImu, with add_imu, add_scan, poll and finish. Warm-start runs as `sync`, as `process` (spawn pool), or `off`.
    - `pointcloud.py` holds the PointCloud2 to xyz conversion.
  - `tools/replay_bag.py`: offline replay of a ROS 1 bag in message order.
    - Respects `<bag>.start`; options `--duration` and `--set key=val`.
    - Writes `odometry.tum`, `timing.json` and `info.json`.
  - `tools/eval_sspp.sh ROBOT EST_TUM OUT_JSON [RAW_BAG]`: runs SKiD-SLAM++'s `eval_traj.py` read-only in docker
    `ros:noetic-perception` (cpuset 19, nice 19).
  - `configs/sim/{common,os1,avia,mid360}.yaml`: sim configs.
    - robot1 = Scout + OS1, robot2 = ANYmal C + Avia, robot3 = drone + Mid-360.
    - Identity extrinsic, because SKiD-SLAM++ feeds a level LiDAR/IMU frame.
  - `kiss_imu_ros1/` (rospy node + launch) and `kiss_imu_ros2/` (rclpy, ament_python).
    - Publish Odometry camera_init→body at the scan stamp, plus TF, an optional path and an optional registered cloud.
    - **Not yet built or run inside ROS** (no local ROS). Python deps for the noetic image are installed in `.pydeps38/`
      (git-ignored, 5.1 GB; torch 2.4.1+cu121, small_gicp, sklearn). Imports were verified inside `sspp-explore:noetic` with
      `PYTHONPATH=/pydeps:/kiss`.
  - `docs/gate_skid_slam_pp.md`: the PRE-DECLARED gate and Addenda A-D. **Read it first; it is append-only.**
- Uncommitted at hand-off, and committed together with this file:
  - fix in `odometry.py` (WarmStart `t0` passed into the training job);
  - `tools/baro/push_to_baro.sh`.

## Gate (summary; full text in docs/gate_skid_slam_pp.md)
- TEST: the prep bags of SKiD-SLAM++ run aFG0YA part 0 (299 s, Campus).
  - Location: `~/research_ws/SKiD-SLAMpp/outputs/lio_check_20261217/aFG0YA_part0/prep_robot{1,2,3}.bag` (+ `.start`).
  - GT: `.../bags/anchor_run_aFG0YA_lio_0.bag`.
- FAST-LIO reference (same evaluator):

  | robot | ATE | final |
  |---|---|---|
  | robot1 | 0.040 m | 0.034 m |
  | robot2 | 0.626 m | 0.888 m |
  | robot3 | 0.034 m | 0.038 m |

- Swap PASS, all three robots: ATE ≤ FAST-LIO and final error ≤ FAST-LIO; no divergence; 3 instances real time (p95 < 100 ms).
- Addendum A (heterogeneous claim): H1, H2 and H3 on robot2 vs the others.
- Addendum B: legged-only swap for robot2.
- Addendum C: DEV = prep.py on `lio_0,lio_1` joined, run from the true start, scored only on 312-600 s. FAST-LIO and
  KISS-IMU get the same cut.
- Addendum D, warm-start latency:
  - PRIMARY: train on the GPU; hand-over at t0 + 30 s + measured training time.
  - SECONDARY: latency 0.
  - CPU training took 860 s, so a CPU run is void.
- Tuning only on DEV, never on TEST.

## Results so far (TEST, part 0)
Raw-IMU PGO ablation (`warmstart.mode=off`), the KISS-IMU backbone without the IMU denoiser. This is NOT the method:

| robot | ATE | final | diverged |
|---|---|---|---|
| robot1 | 0.194 | 0.237 | no |
| robot2 | 2.025 | 2.293 | no |
| robot3 | **0.007** | 0.008 | no |

- Timing on 1 core with 1 GICP thread: ~68 ms/scan mean, p95 73 ms.
- One max of 11.5 s in robot2 timing is still unexplained; check `runs/test/raw_robot2/steps.jsonl`.
- Void: `runs/test/_void_ws_robot1_cpu_latency` (CPU training; never evaluated).
- Smoke run: robot1's sim gyro shows 10-15 deg/s bursts while LO shows none. That noise is the motivation for the denoiser.
- SKiD-SLAM++ has its own IMU diagnosis runs (`diag_noisyimu_*`, `diag_gtimu_*` in that outputs folder). Read them before interpreting.

## Next steps (in order)
1. **Run on BARO** (Hogyun 2026-12-18: all KISS-IMU work on BARO).
   - Run `tools/baro/push_to_baro.sh` once SKiD-SLAM++ says its run 9 has ended (it asked us not to load the desktop
     disk before that).
   - The script copies: the image `sspp-explore:noetic`; the code, `.pydeps38` and SKiD-SLAM++ `lio_check` tools; and the bags, to
     `~/Research/Hogyun/kissimu` (code) and `/data/Hogyun/kissimu` (data, noexec).
2. **PRIMARY warm-start runs on BARO GPU 3**, robots 1-3:
   `python3 tools/replay_bag.py configs/sim/<os1|avia|mid360>.yaml <prep_robotN.bag> --out runs/test/ws_robotN`.
   - Warm-start sync on CUDA.
   - Check that `info.json` shows hand-over before the bag ends.
   - Then evaluate each run with eval_traj.py. Adjust the eval_sspp.sh paths for BARO.
3. SECONDARY runs with latency 0. Check how `warmstart.latency` is named in `configs/warmstart.yaml` / odometry.py.
4. DEV runs:
   - build the joined prep bag (SKiD-SLAM++ `prep.py lio_0.bag,lio_1.bag robotN OUT.bag`);
   - run FAST-LIO with `FASTLIO_WS=... run_fastlio.sh PREP os1|avia|mid360 OUT.tum PORT`, avoiding ports 11311, 14701-14732 and 15711/15721/15731;
   - cut both TUMs to 312-600 s and score.
5. Live ANYmal test on BARO:
   - SKiD-SLAM++ branch `m3h-solo` (b8bb0c3; worktree `~/research_ws/SKiD-SLAMpp/wt_m3hsolo`, read-only). Mirror with `git archive`.
   - Its thirdparty submodules are NOT initialized; bundle them from the main repo's `.git/modules`.
   - Build in your own container `kissimu-live` (GPU 3).
   - Launch:
     ```
     SKID_SOLO=robot2 SKID_R2_LIO_BACKEND=fastlio SKID_CONFIG=sspp SKID_GAZEBO_SEED=103 SKID_SLOT=<free> SKID_DISPLAY=:<free> SKID_RERUN=false bash exploration/scripts/run_scene.sh
     ```
   - Attach the KISS-IMU ROS1 node to `/robot2/fastlio/{points,imu}` and publish only on `/robot2/kiss_imu/odometry`. Never publish on `/robot2/lio_core/odometry`.
   - Needs ~6-8 cores and ~10 GB.
6. Report the per-robot table (KISS-IMU vs raw PGO vs FAST-LIO) and the gate verdict to Hogyun (in Korean) and to the
   Coauthor Manager.

## Rules
- Desktop: never run during a SKiD-SLAM++ "strictly alone" run. Otherwise use cores 16-19 only (`taskset`, `nice -n 19`),
  and no GPU unless SKiD-SLAM++ says it is free. The heavy 3-instance real-time test needs their OK.
- BARO (`ssh baro-ts`):
  - use GPU 3 only and containers named `kissimu-*`;
  - stop ours whenever an Eunbyeol container (`marslab-*-eunbyeol*`) runs a sim;
  - never touch others' containers or files; kill by PID only (no `pkill -f`, since it self-matches over ssh);
  - clean up after use;
  - `/data` is noexec, so keep envs and binaries under `~/Research/Hogyun`.
- Never modify SKiD-SLAM++ code, worktrees (`wt_*`) or outputs. Read only. No bare `git stash` there.
- No pushes, no downloads beyond what is listed, TEST stays sealed (no tuning on part 0), gate doc append-only.
