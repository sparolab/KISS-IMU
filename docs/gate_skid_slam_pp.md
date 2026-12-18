# KISS-IMU vs FAST-LIO gate for the SKiD-SLAM++ odometry swap (pre-declared 2026-12-18 13:05 KST, before any test result)

Agreed with Coauthor Manager (CM) and SKiD-SLAM++ (12-18). IM runs it; SKiD-SLAM++ swaps only after a PASS and Hogyun's decision.

## Data
- TEST = SKiD-SLAM++ prep bags aFG0YA_part0/prep_robot{1,2,3}.bag (300 s each, from the gated start; robot1 Scout + OS1,
  robot2 ANYmal C + Avia, robot3 drone + Mid-360). GT from anchor_run_aFG0YA_lio_0.bag.
- FAST-LIO reference = SKiD-SLAM++'s own offline FAST-LIO TUMs on the same bags (fastlio_robot{1,2,3}.tum), evaluated with
  the same evaluator: ATE 0.040 / 0.626 / 0.034 m, final 0.034 / 0.888 / 0.038 m.
- Evaluator = SKiD-SLAM++ wt_m3h/exploration/tools/lio_check/eval_traj.py, unchanged (tools/eval_sspp.sh runs it read-only).
- Smoke checks on the first 60 s of robot1 (pipeline debugging) were run before this note; they inform nothing below.

## Configuration rule
- Primary = configs/sim/<sensor>.yaml as committed with this note: the repository's default PGO + warm-start settings, only
  the sensor ranges (FAST-LIO blind) and identity extrinsics changed. No parameter is tuned on the TEST bags.
- Any tuning, if needed, uses DEV data only (aFG0YA part 1, 312-600 s, prepared the same way) and is recorded here before
  the TEST run that uses it. A raw-IMU PGO (warmstart off) is reported beside the primary as an ablation, not as a second try.

## PASS (all must hold)
1. Accuracy, per robot, not averaged: ATE RMSE <= FAST-LIO AND final error <= FAST-LIO on ALL of robot1, robot2, robot3.
2. Validity: no divergence flag from the evaluator, no early end, no non-finite pose.
3. Real time: three instances at once (one per robot, as in the sim), p95 per-scan processing < 100 ms at 10 Hz, no growing
   backlog. Run only with SKiD-SLAM++'s OK, outside its measurement windows. CPU cores used are reported.
Otherwise FAIL (or PARTIAL with the per-robot table), reported to CM as is; no re-run with changed settings counts as the gate.

## Addendum A (2026-12-18, before any robot2/robot3 result; robot1 still running): heterogeneous-odometry claim
Hogyun's intended story: a heterogeneous team needs ONE odometry that holds on every platform; a fixed-noise LIO
(FAST-LIO) breaks on the legged robot, KISS-IMU's per-run self-supervised IMU denoising fixes that.
This is a separate claim from the swap gate (which stays as written). Pre-declared reading:
- H1 (legged): robot2 (ANYmal) ATE RMSE and final error both < FAST-LIO's (0.626 m / 0.888 m), on the TEST bag, and also
  on the DEV segment (part 1) against FAST-LIO run there by the same runner, so it is not one lucky segment.
- H2 (no loss elsewhere): robot1 and robot3 ATE within max(0.05 m, 2x FAST-LIO) of FAST-LIO, no divergence.
- H3 (mechanism): the robot2 gain comes from the IMU path: warm-start KISS-IMU beats the raw-IMU PGO ablation on robot2,
  and FAST-LIO's robot2 error grows in the turn-in-place / impact intervals (SKiD-SLAM++ noted 35-49 s).
Claim supported only if H1 and H2 hold; H3 decides whether it can be attributed to the IMU denoising.
All three robots are reported whatever the outcome.

## Addendum B (2026-12-18 13:11, before any robot2 result): per-robot swap for the legged robot only
Hogyun: if KISS-IMU is better only on the legged robot, it may become that robot's odometry alone. SKiD-SLAM++ already
selects backends per robot (SKID_R<N>_LIO_BACKEND). Per-robot swap gate for robot2 (ANYmal): Addendum A H1 (TEST and DEV)
+ validity + real time (p95 < 100 ms for the robot2 instance while the other two run FAST-LIO). robot1/robot3 keep FAST-LIO
unless they pass the original gate. CM's note applies: the same per-robot odometry must then be used by every method in the
results table, baselines included.

## Addendum C (2026-12-18 13:20, before any DEV run): DEV protocol
Per SKiD-SLAM++: part 1 cannot be prepared alone (no still start). DEV = prep.py on lio_0 + lio_1 joined (true start),
both estimators run continuously over the whole 600 s, scored ONLY on 312-600 s: the TUM is cut to that window and
eval_traj.py anchors it at the GT pose at its first stamp (segment ATE / final error). Same cut for FAST-LIO and KISS-IMU.
FAST-LIO via SKiD-SLAM++'s run_fastlio.sh and its build (read-only), sensor per lio_common.SENSOR.

## Addendum D (2026-12-18 13:21, before any TEST accuracy was read): training latency
The first TEST robot1 warm-start run trained on ONE CPU core (GPU held for SKiD-SLAM++ run 9): 860 s for the training, so
with latency=measured the hand-over would fall at +890 s, after the 300 s bag ends, i.e. a raw-IMU run in disguise. It was
stopped and set aside (runs/test/_void_*), never evaluated. Rule from here on:
- PRIMARY warm-start runs train on the GPU (as a robot with an onboard GPU would), latency = measured wall time of that
  training, hand-over at t0 + 30 s + latency. Run only once SKiD-SLAM++ releases the GPU.
- SECONDARY (reported, not gating): latency 0, hand-over at t0 + 30 s: the method's ceiling with instant training (the
  README's "released checkpoint at 30 s" row is the same idea).
- The raw-IMU ablation needs no training and runs now on core 19.

## Result 1 (2026-12-18 14:40): PRIMARY TEST (BARO GPU 3, warm-start sync, latency measured)
| robot | KISS-IMU ATE / final | raw-IMU PGO ATE / final | FAST-LIO ATE / final | hand-over |
|---|---|---|---|---|
| robot1 Scout+OS1 | 0.193 / 0.236 | 0.194 / 0.237 | 0.040 / 0.034 | +225 s (train 195 s) |
| robot2 ANYmal+Avia | 2.380 / 2.688 | 2.025 / 2.293 | 0.626 / 0.888 | +179 s |
| robot3 drone+Mid-360 | 0.007 / 0.008 | 0.007 / 0.008 | 0.034 / 0.038 | +192 s |
Verdict: swap gate FAIL (robot1, robot2). Addendum A H1 FAIL on TEST; Addendum B (legged-only swap) FAIL.
robot3 alone beats FAST-LIO (5x), from the PGO backbone, not the denoiser (hand-over at 192 s, raw identical).
robot2 diagnosis (not a tuning input): almost all error enters at 67-71 s while GT path is flat (robot standing);
LO Hessian min eigenvalue drops from 1e2-1e3 to 12-20 (Avia narrow FOV, degenerate view) and the degenerate LO
estimates are still accepted (0.2-0.9 m jumps per scan). Both runs share it; their 0.35 m gap appears before
hand-over (run-to-run variation, not the denoiser). Training latency (180-195 s on a 3090) leaves <= 120 s of
corrected IMU: the denoiser is not tested by this primary run. Secondary (latency 0) running.

## Addendum E (2026-12-18 ~14:55, before any DEV result): robot2-only method selection
Hogyun: only the ANYmal (robot2) matters now; idea: KISS-ICP inside KISS-IMU. Selection uses robot2 DEV ONLY
(Addendum C window 312-600 s); TEST part 0 is run ONCE with the selected variant, compared with FAST-LIO 0.626/0.888.
Candidates (all with the committed configs/sim/avia.yaml otherwise, warm-start as in the primary run):
- V0 as committed (small_gicp GICP, keyframe submap)
- V1 lo.map.name=voxel_hash (KISS-ICP-style local voxel map, small_gicp registration)
- V2 KISS-ICP registration (kiss_icp 1.2.3 point-to-point ICP on its own voxel map, adaptive threshold) as the LO,
  information = fixed sigmas (KISS-ICP gives no Hessian)
- V3 V0 + lo.gate.mahalanobis = 16.81 (chi2 6 dof, 99 %): reject LO that disagrees with the IMU prediction
- V4 best of V1/V2 + V3
Pick: lowest DEV segment ATE among variants without divergence; ties -> fewer changes. If none beats FAST-LIO on DEV,
report that and stop (no TEST run).

## Addendum E.1 (2026-12-18 ~15:05, before any DEV result): narrowed by Hogyun
"ICP만 바꿔보자: KISS-IMU의 GICP를 KISS-ICP로". Only V2 (KISS-ICP registration, everything else as committed) is
tried; V0 is run on DEV only as the reference. V1/V3/V4 dropped. Rule unchanged: V2 must beat FAST-LIO on robot2 DEV
(312-600 s) to get its single TEST run.

## Addendum E.2 (2026-12-18 ~15:15, before any DEV result): one more robot2 DEV candidate
Hogyun: trust the IMU rotation more. V2r = V2 (avia_kissicp.yaml) + lo.info.rot_sigma = 0.05 (was 0.01): rotation
led by the IMU, position by KISS-ICP. Same DEV rule; at most one TEST run for the single DEV winner of {V2, V2r}.

## Result 2 (2026-12-18 ~15:40): robot2 DEV (312-600 s, lio_1 GT), BARO
| variant | ATE | final |
|---|---|---|
| V0 as committed (GICP) | 0.033 | 0.021 |
| V2 KISS-ICP LO | 0.282 | 0.302 |
| V2r KISS-ICP + rot_sigma 0.05 | 0.298 | 0.367 |
| FAST-LIO | 0.053 | 0.034 |
Verdict (E.1/E.2): neither V2 nor V2r beats FAST-LIO on DEV -> no TEST run. KISS-ICP inside KISS-IMU is worse
than its GICP LO by ~8x here. V0 beats FAST-LIO on DEV but failed TEST (one degenerate stand-still at 67-71 s);
DEV holds no such event, so it cannot select a fix for it. Secondary TEST (latency 0): robot1 0.187/0.217,
robot2 2.355/2.662, robot3 0.007/0.008: the denoiser does not change the picture.

## Addendum F (2026-12-18 ~15:55, before any run of these variants): stand-still / degeneracy handling for robot2
Hogyun: go ahead with stationarity + degeneracy handling. Variants (configs/sim/avia.yaml + one block each):
- Z  zupt: IMU-only stationarity test per scan interval (mean |gyr| < 0.03 rad/s and std |acc| < 0.15 m/s^2, values
     fixed now) -> zero-velocity factor (0.01 m/s) + position hold p_j = p_i (0.005 m) on that node.
- D  degeneracy: LO information keeps only Hessian eigen-directions with eigenvalue >= 0.1 x the running median of
     accepted scans' min eigenvalue (others get only the floor), instead of the full Hessian.
- ZD both.
DEV (no real degeneracy in part 1): (a) the plain robot2 DEV of Result 2 (must not get worse than V0 by > 0.01 m),
(b) DEV-stress: same bag, scans in 5 s windows starting at 330, 390, 450, 510, 570 s cropped to a 20 deg azimuth
sector (a synthetic narrow view; windows fixed now, chosen without looking at the trajectory). Pick: lowest (b) ATE
among variants that pass (a); it gets ONE TEST run (part 0) against FAST-LIO 0.626 / 0.888. None better than V0 on
(b) -> report, no TEST run.

## Addendum F.1 (2026-12-18 ~16:15, before any variant result): ZUPT thresholds set on DEV
A functional smoke (8 s, no evaluation) flagged no stand-still at all: the F values (std |acc| < 0.15) assumed a quiet
IMU, but the standing ANYmal's sim IMU jitters. Measured on DEV only (t >= 312.3 s, GT speed; tools/baro/zupt_stats_dev.py):
standing intervals have mean |gyr| p99 0.009 rad/s but std |acc| p50 0.65 / p99 1.43 m/s^2; moving (> 0.1 m/s) mean
|gyr| p50 0.18. New thresholds: mean |gyr| < 0.015 and std |acc| < 1.5 -> standing recall 0.994, moving false
positives 0.000, slow 0.02-0.1 m/s flagged 0.21. Everything else in F unchanged.

## Result 3 (2026-12-18 ~16:45): Addendum F, robot2 DEV-stress (5 x 5 s windows cropped to 20 deg)
| variant | ATE | final |
|---|---|---|
| V0 | 0.038 | 0.024 |
| Z (ZUPT) | 0.044 | 0.020 |
| D (degenerate directions dropped) | 1.368 | 2.079 |
| ZD | 0.069 | 0.023 |
Verdict: none beats V0 on DEV-stress -> no TEST run (rule F). D is harmful (directions left to the IMU drift).
Caveat: the synthetic crop is far milder than the TEST failure: LO min eigenvalue in the windows median 1.7e3
(13x below DEV median 2.3e4) vs 12-20 at TEST 67-71 s; V0 itself barely degrades (0.033 -> 0.038). This DEV
cannot select a fix for the TEST event; a DEV recording with a real stand-still degeneracy is needed.
Plain-DEV run of Z stopped (not needed by the rule).

## Addendum G (2026-12-18 ~16:30, before any run of it): ANYmal = FAST-LIO kept + Holistic Fusion with leg odometry
Hogyun: best is not to replace FAST-LIO; look for a legged LIO that uses the joint values; Holistic Fusion (ETH RSL,
github leggedrobotics/holistic_fusion @6e2b3a8) chosen. Plan: FAST-LIO unchanged; HF fuses IMU + FAST-LIO pose (as
drifting LiDAR odometry) + a leg-velocity unary from our kinematic leg odometry (joint_states + tbai contact flags +
the ANYmal C URDF; stance-foot velocity = 0), output = the robot's odometry.
The aFG0YA bags have no joint states, so a NEW split is needed: two new solo-ANYmal Campus recordings (SKID_SOLO=robot2,
FAST-LIO backend, m3h-solo + kissimu-dev on BARO) with /robot2/{velodyne_points,imu/data,joint_states,tbai/state,
fastlio/odometry} + GT: DEV = seed 211, TEST = seed 307, each 600 s. TEST is only replayed once, after HF settings are
fixed on DEV. Gate: HF ATE and final error < FAST-LIO's on TEST, no divergence, real time. Reported whatever happens.

## Addendum H (2026-12-18 ~17:00, before any leg run): KISS-IMU + leg-velocity factor, beside Holistic Fusion
Hogyun: attach only the legged state-estimation factor. KISS-IMU's own graph (numpy, not GTSAM) gets a
LegVelocityFactor (R^T v = v_leg, sigma = 0.05 + stance spread, Huber 3; Jacobian checked numerically) from our
kinematic leg odometry (tools/legged/leg_odometry.py; contacts from tbai, velocity of the LiDAR point 0.25,0,0.45).
Config configs/sim/avia_leg.yaml (avia.yaml + leg block, values fixed now). Same new split as Addendum G
(DEV seed 211, TEST seed 307). Compared on TEST: FAST-LIO, KISS-IMU V0, KISS-IMU+leg, FAST-LIO+HF (if HF builds).
A method "wins" if ATE and final < FAST-LIO's on TEST. Leg sigma / contact order may be tuned on DEV only.

## Addendum I (2026-12-18 ~17:50, after DEV, before any TEST run): frozen settings for TEST
Leg odometry check on DEV (first 338 s, vs /gazebo/model_states body velocity at the LiDAR point): axes match
(diagonal corr x 0.49, y 0.95, z 0.64; RMS x 0.20, y 0.03, z 0.10 m/s); contact order LF,RF,LH,RH is the best of 5
orders; no time lag (best at 0). x is the weak axis (foot slip / gait), y is clean.
DEV tuning (avia_leg, partial 333 s then full 600 s; ATE / final m):
- partial: V0 0.447/0.731, leg 0.05+spread 0.470/0.774; spread_gain 0: sigma 0.40 0.441, 0.25 0.411, 0.15 0.385,
  0.10 0.314/0.553; anisotropic [0.3,0.15,0.15] 0.469, [1.0,0.05,0.3] 0.450; FAST-LIO 0.639/0.908.
- full: FAST-LIO 0.787/0.907; KISS-IMU V0 DIVERGES (9.9/21.4, stand-still degeneracy after 333 s);
  leg sigma 0.10 0.534/0.771, 0.05 0.459/0.491, 0.03 1.148/0.928 (all spread_gain 0).
- HF (anymal_estimator_graph, sim overrides tools/legged/hf/anymal_sim_overrides.yaml; output = real-time smoother
  /holistic_fusion/opt_odometry_world_imu; the IMU-propagated est_* topic is 2.9-3.1 m ATE and not used):
  with leg 0.655/0.790, without leg 0.622/0.751.
FROZEN for TEST (seed 307, run once): KISS-IMU+leg = avia_leg.yaml with sigma 0.05, spread_gain 0.0;
FAST-LIO+HF = overrides above, leg velocity on (Addendum G method); HF without leg reported as ablation only.
Gate unchanged: a method wins if ATE and final < FAST-LIO's on TEST, no divergence; real time (KISS-IMU replay
68 ms/scan at 10 Hz scans on 6-8 shared BARO cores).

## Result 4 (2026-12-18 ~18:10): TEST seed 307, run once with the Addendum I settings (ATE / final / max, m)
- FAST-LIO (recorded live): 0.420 / 0.484 / 0.503
- KISS-IMU V0: 0.100 / 0.092 / 0.438 (no divergence on this TEST; it diverged on full DEV and on the old TEST)
- KISS-IMU + leg (sigma 0.05, spread 0): 1.050 / 1.075 / 1.215 -> FAILS the gate
- FAST-LIO + HF with leg velocity (frozen candidate): 0.553 / 0.514 -> FAILS the gate
- FAST-LIO + HF without leg (ablation, not a declared candidate): 0.299 / 0.312 (DEV 0.622 / 0.751 vs FAST-LIO 0.787 / 0.907)
Decision by the gate: neither legged candidate wins -> robot2 keeps FAST-LIO. V0 passes this TEST but is not
adopted: it diverged on full DEV (stand-still degeneracy), so it is not reliable across seeds.
Reading: our kinematic leg velocity hurts (x RMS 0.20 m/s vs GT; slip/gait), in both graphs. HF's gain comes
from its IMU smoother around FAST-LIO, not from the leg term; adopting HF without leg would need its own
pre-declared gate and a fresh TEST seed (not this one).

## Addendum J (2026-12-18 ~18:30, before any run of it): FAST-LIO + Holistic Fusion WITHOUT leg, fresh TEST
Hogyun: go with Holistic Fusion. The no-leg variant was only an ablation in Result 4, so it gets its own gate on an
unseen seed. Method frozen now: anymal_estimator_graph, using_legged_velocity_unary false, overrides
tools/legged/hf/anymal_sim_overrides.yaml (commit bf3bdae), inputs /robot2/imu/data + /robot2/fastlio/odometry,
output /holistic_fusion/opt_odometry_world_imu. No tuning. TEST2 = solo robot2, FAST-LIO backend, seed 401, 600 s.
Win: ATE and final < FAST-LIO's on TEST2, no divergence. Also reported (not gating): output rate/latency.

## Result 5 (2026-12-18 ~20:45): gate J, TEST2 seed 401 (first recording corrupted by a stray second recorder,
re-recorded 19:14-20:13 with the flock fix 3937618; same seed, nothing scored on the broken one)
- FAST-LIO: ATE 0.772 / final 0.932 / max 1.054 (588 s)
- FAST-LIO + HF without leg (opt): 0.960 / 1.061 / 1.423 (569 s; est after init 0.961 / 1.057)
-> FAILS. robot2 keeps FAST-LIO. Over three seeds HF-no-leg vs FAST-LIO ATE: 0.622 vs 0.787, 0.299 vs 0.420,
0.960 vs 0.772 -> not a reliable gain.
