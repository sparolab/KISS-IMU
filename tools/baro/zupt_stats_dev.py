"""DEV only (t >= 312.3 s): per 0.1 s interval, mean |gyr| and std |acc| of robot2's IMU vs GT speed, to set ZUPT thresholds."""
import sys, numpy as np, rosbag
sys.path.insert(0, '/tools')
from lio_common import load_gt, gt_lidar
D = '/data/Hogyun/kissimu'
gt = load_gt(f'{D}/data/bags/anchor_run_aFG0YA_lio_1.bag', 'robot2'); tg, pg, Rg = gt_lidar(gt, 'robot2')
T, G, A = [], [], []
for _, m, _ in rosbag.Bag(f'{D}/data/dev/prep_robot2.bag').read_messages(topics=['/imu']):
    t = m.header.stamp.to_sec()
    if t < 312.3: continue
    T.append(t); G.append([m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z])
    A.append([m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z])
T, G, A = map(np.array, (T, G, A))
edges = np.arange(T[0], T[-1], 0.1); idx = np.searchsorted(T, edges)
rows = []
for a, b, t0 in zip(idx[:-1], idx[1:], edges[:-1]):
    if b - a < 3: continue
    i0, i1 = np.searchsorted(tg, [t0, t0 + 0.1])
    if i1 <= i0 or i1 >= len(tg): continue
    v = np.linalg.norm(pg[i1] - pg[i0]) / max(tg[i1] - tg[i0], 1e-3)
    rows.append((v, np.linalg.norm(G[a:b], axis=1).mean(), np.linalg.norm(A[a:b], axis=1).std()))
R = np.array(rows); still = R[:, 0] < 0.02; mov = R[:, 0] > 0.1
print('intervals', len(R), 'still', still.sum(), 'moving', mov.sum())
for name, m in (('still', still), ('moving', mov)):
    print(name, 'gyr_mean p50/p90/p99', np.percentile(R[m, 1], [50, 90, 99]).round(4), 'acc_std p50/p90/p99', np.percentile(R[m, 2], [50, 90, 99]).round(4))
for g, s in ((0.02, 1.5), (0.015, 1.5), (0.02, 1.2)):
    det = (R[:, 1] < g) & (R[:, 2] < s)
    print(f'gyr<{g} acc_std<{s}: still recall {det[still].mean():.3f}, moving false-positive {det[mov].mean():.4f}, '
          f'slow (0.02-0.1 m/s) flagged {det[~still & ~mov].mean():.3f}')
