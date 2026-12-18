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

---
## UPDATE 2026-12-18 ~23:00 (IDEA Manager)
Supersedes the task list above. Details live in `docs/gate_skid_slam_pp.md` (append-only); this is a pointer map.

### Gate results (docs/gate_skid_slam_pp.md, Results 1-5; ATE/final m)
- R1 (14:40, old TEST): KISS-IMU fails on robot1 (0.19 vs FAST-LIO 0.04) and robot2 (2.38 vs 0.63; stand-still LO
  degeneracy at 67-71 s). Wins on robot3, the drone (0.007 vs 0.034).
- R2 (15:40, robot2 DEV): KISS-ICP LO variants worse than V0's GICP. No TEST run.
- R3 (16:45, DEV-stress): ZUPT / degenerate-direction variants: none beats V0. No TEST run.
- R4 (18:10, new split: DEV seed 211, TEST seed 307, 600 s solo recordings with joints):
  - Leg candidates fail TEST: KISS-IMU+leg-velocity factor 1.05; FAST-LIO+HF+leg 0.55; FAST-LIO 0.42.
  - Our kinematic leg velocity is too noisy: x RMS 0.20 m/s vs GT, from foot slip.
- R5 (20:45, TEST2 seed 401): HF without leg 0.96 vs FAST-LIO 0.77, recorded as a fail. Later found to be an eval
  artifact. `eval_traj.py` anchors at the first stamp, and HF starts ~19 s later. Same-start re-score, seeds
  211/307/401: FAST-LIO 0.92/0.32/0.77 vs HF 0.62/0.30/0.96. HF tracks FAST-LIO within 8 cm RMS on all seeds, so it is
  effectively equal. Not yet appended to the gate doc (open item).

### Final run-12 assignment (Hogyun, ~21:00; he asked for different odometry per robot, no more verification)
- robot1 Scout: FAST-LIO.
- robot2 ANYmal: FAST-LIO + Holistic Fusion (IMU smoother, no leg term).
  - Backend `fastlio_hf`. SKiD-SLAM++ integrated it with HF inside the sim container (not my sidecar).
  - HF params: `tools/legged/hf/anymal_sim_overrides.yaml`. Relay: `hf_relay.py`, which uses HF `est_` on FAST-LIO
    stamps and frames and passes FAST-LIO through until HF is up.
  - Inputs used in all my evals: `opt_` for scoring, raw `/robot2/imu/data` for the IMU.
- robot3 drone: KISS-IMU, b98a562 or later. That commit publishes the exact scan header stamp; before it, the
  from_sec round trip truncated ~50% of stamps by 1 ns.
- The live closed loop of `fastlio_hf` has not been verified by me. The numbers come from 1x bag replays.

### Code: all LOCAL, nothing pushed
- KISS-IMU branch `ros-wrappers` has no upstream; origin has only main and icra2026. Local HEAD is 1842f53, mirrored
  by rsync to BARO `~/Research/Hogyun/kissimu/KISS-IMU` (mounted as /kiss). Today's main commits:
  - b8d66bf: leg factor;
  - bf3bdae: HF overrides and replay;
  - b98a562: stamp fix;
  - 3937618: recorder flock;
  - 1842f53: HF live sidecar and relay.
- SKiD dev clone on BARO `~/Research/Hogyun/kissimu/dev/SKiD-SLAM`, branch `kissimu-dev`. Local commits on top of
  b8bb0c3:
  - 0da06fe / d6964dd: backend kissimu;
  - 6787eaf / e870630: backend fastlio_hf, using hf_relay.py.
  SKiD-SLAM++ has its own integration (run12-odom, e.g. f8ce164). Theirs is authoritative for run 12.
- Holistic Fusion clone: BARO `~/Research/Hogyun/kissimu/dev/holistic_fusion` (leggedrobotics @6e2b3a8). Catkin ws
  is `dev/hf_ws`, with 5 packages built.

### BARO state (ssh baro-ts)
- Running: `kissimu-hf` (image `kissimu-hf:noetic`, 10.9 GB, host network, --cpus 6). Idle: no ROS process left.
  - Inside it only, `/usr/include/eigen3` was moved aside and symlinked to Eigen 3.4 (/usr/local/include/eigen3).
    This is NOT baked into the image; redo it if the container is recreated.
  - The Dockerfile is at `~/Research/Hogyun/kissimu/dev/hf_image`. It builds GTSAM 4.3 without TBB, Ceres or unstable.
- Stopped: `kissimu-solo` (sspp-explore:noetic, the recording container).
- Data in `/data/Hogyun/kissimu/solo_out/live/`:
  - `anymal_{dev_s211,test_s307,test2_s401}`: full bags with joints and GT, prep.bag, leg CSVs, kiss_*/fastlio/hf_* results.
  - `anymal_hflive_s401`: the aborted live test.
  - `partial/`: DEV scratch.
  About 8 GB in total.
- Trap: after restarting kissimu-solo, delete stale `/tmp/.X140-lock` and `/tmp/.X11-unix/X140`, or Xvfb is skipped
  and run_scene exits at once.

### Open items
1. Append R5's same-start re-score to the gate doc. Fix `eval_traj.py` to compare methods from a common start time.
2. SKiD-SLAM++ run-12 smoke: confirm the relay log shows rising "from HF" counts (HF init ~30-40 s sim time). If
   they switch HF's IMU to `/robot2/fastlio/imu` (untested by me), check it initializes.
3. Decide with Hogyun: push KISS-IMU `ros-wrappers` (b98a562 matters for the drone), and whether to delete the
   ~8 GB bags and the kissimu-hf container/image.
4. Possible follow-up, not started: a leg-velocity bias state (VILENS-style) if legged odometry is to matter.
