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
