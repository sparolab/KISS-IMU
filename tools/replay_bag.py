"""Run online KISS-IMU over a ROS 1 / ROS 2 bag without ROS (rosbags reader), message by message in bag order,
exactly as the ROS node would receive them. Writes the odometry as TUM (the IMU frame relative to its pose at the
first scan, as FAST-LIO's /Odometry in camera_init) plus per-scan timing.

    python3 tools/replay_bag.py configs/sim/os1.yaml BAG --imu /imu --points /points --out runs/replay/robot1
    # write the PGO world instead of the first-scan frame
    python3 tools/replay_bag.py ... --frame world

Outputs in --out: odometry.tum, online.txt / smoothed.txt / steps.jsonl (pipeline log, world frame), timing.json
(per-scan processing ms: mean / p50 / p95 / max, the scans per second it sustains), info.json (warm-start).
"""

import argparse
import json
import os
import sys
import time

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from kiss_imu.config import load_config  # noqa: E402
from kiss_imu.online import OnlineKissImu  # noqa: E402
from kiss_imu.online.pointcloud import cloud_to_xyz  # noqa: E402


def stamp(msg):
    s = msg.header.stamp
    if hasattr(s, 'nanosec'):                       # rosbags / ROS 2 style
        return s.sec + 1e-9 * s.nanosec
    return s.secs + 1e-9 * s.nsecs                  # ROS 1 rospy/rosbag style


def messages(path, topics):
    try:
        from rosbags.highlevel import AnyReader
    except ImportError:                             # inside a ROS 1 image: use rosbag (same recorded order)
        import rosbag
        with rosbag.Bag(path) as b:
            have = set(b.get_type_and_topic_info().topics)
            missing = set(topics) - have
            if missing:
                raise SystemExit(f'{path}: no topic(s) {sorted(missing)}; has {sorted(have)}')
            for topic, m, _ in b.read_messages(topics=topics):
                yield topic, m
        return
    from pathlib import Path
    with AnyReader([Path(path)]) as r:
        conns = [c for c in r.connections if c.topic in topics]
        missing = set(topics) - {c.topic for c in conns}
        if missing:
            raise SystemExit(f'{path}: no topic(s) {sorted(missing)}; has {sorted({c.topic for c in r.connections})}')
        for c, _, raw in r.messages(connections=conns):
            yield c.topic, r.deserialize(raw, c.msgtype)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('config')
    ap.add_argument('bag')
    ap.add_argument('--imu', default='/imu')
    ap.add_argument('--points', default='/points')
    ap.add_argument('--out', required=True)
    ap.add_argument('--frame', choices=['first', 'world'], default='first')
    ap.add_argument('--start', type=float, help='skip messages stamped before this (e.g. the <bag>.start gate)')
    ap.add_argument('--duration', type=float, help='stop this many seconds after the first message used')
    ap.add_argument('--degrade', default='', help='DEV stress: comma list of T0:T1 (bag stamps, s) where each scan is '
                    'cropped to an azimuth sector of --degrade-deg around +x (synthetic narrow view)')
    ap.add_argument('--degrade-deg', type=float, default=20.0)
    ap.add_argument('--leg', help='leg-odometry CSV (tools/legged/leg_odometry.py: t vx vy vz n spread, body frame); '
                    'fed in time order with the IMU (needs leg.enabled in the config)')
    ap.add_argument('--set', nargs='*', default=[], dest='overrides', metavar='KEY=VALUE')
    a = ap.parse_args()
    windows = [tuple(map(float, w.split(':'))) for w in a.degrade.split(',') if w]
    leg = np.loadtxt(a.leg, ndmin=2) if a.leg else np.zeros((0, 6))
    k_leg = 0
    n_degraded = 0
    cfg = load_config(a.config, a.overrides)
    os.makedirs(a.out, exist_ok=True)
    json.dump(cfg, open(os.path.join(a.out, 'config.json'), 'w'), indent=1)
    if a.start is None and os.path.exists(a.bag + '.start'):
        a.start = float(open(a.bag + '.start').read().split()[0])
    ext = cfg.get('extrinsics') or {}
    odo = OnlineKissImu(cfg, a.config, out_dir=a.out, R_I_L=ext.get('R_I_L'), t_I_L=ext.get('t_I_L'))
    tum, ms = [], []
    n_imu = n_scan = 0
    wall0 = time.time()
    t_first = t_last = None

    def drain():
        tic = time.perf_counter()
        res = odo.poll()
        if res:
            dt = 1e3 * (time.perf_counter() - tic) / len(res)
            for r in res:
                T = r.T if a.frame == 'first' else r.T_world
                q = Rotation.from_matrix(T[:3, :3]).as_quat()
                tum.append([r.t, *T[:3, 3], *q])
                ms.append(dt)

    for topic, m in messages(a.bag, [a.imu, a.points]):
        t = stamp(m)
        if a.start is not None and t < a.start:
            continue
        t_first = t if t_first is None else t_first
        if a.duration is not None and t > t_first + a.duration:
            break
        t_last = t
        if topic == a.imu:
            w, f = m.angular_velocity, m.linear_acceleration
            odo.add_imu(t, (w.x, w.y, w.z), (f.x, f.y, f.z))
            n_imu += 1
            while k_leg < len(leg) and leg[k_leg, 0] <= t:     # leg odometry up to this IMU stamp
                if leg[k_leg, 4] > 0:
                    odo.add_leg(leg[k_leg, 0], leg[k_leg, 1:4], leg[k_leg, 5])
                k_leg += 1
            if odo.pending:                     # a scan may now be complete
                drain()
        else:
            xyz = cloud_to_xyz(m)
            if any(t0 <= t < t1 for t0, t1 in windows):
                xyz = xyz[np.abs(np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0]))) <= 0.5 * a.degrade_deg]
                n_degraded += 1
            odo.add_scan(t, xyz)
            n_scan += 1
            drain()
        if n_scan and n_scan % 500 == 0 and topic != a.imu:
            print(f'  {n_scan} scans, {len(tum)} poses, {time.time() - wall0:.0f} s wall, '
                  f'{np.mean(ms[-500:]) if ms else 0:.1f} ms/scan', flush=True)
    odo.finish(a.out)
    np.savetxt(os.path.join(a.out, 'odometry.tum'), np.array(tum), fmt='%.9f')
    ms = np.array(ms)
    sim = (t_last - t_first) if t_first is not None else float('nan')
    timing = dict(scans_in=n_scan, imu_in=n_imu, poses=len(tum), sim_s=sim, wall_s=time.time() - wall0,
                  ms_mean=float(ms.mean()) if len(ms) else None, ms_p50=float(np.percentile(ms, 50)) if len(ms) else None,
                  ms_p95=float(np.percentile(ms, 95)) if len(ms) else None, ms_max=float(ms.max()) if len(ms) else None,
                  imu_dropped=odo.io.buf.n_dropped, imu_rate=float(odo.io.buf.rate))
    timing["n_degraded_scans"] = n_degraded
    json.dump(timing, open(os.path.join(a.out, 'timing.json'), 'w'), indent=1)
    json.dump(odo.info, open(os.path.join(a.out, 'info.json'), 'w'), indent=1, default=str)
    print(json.dumps(timing))


if __name__ == '__main__':
    main()
