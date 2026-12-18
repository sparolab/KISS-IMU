"""Online KISS-IMU: the sliding-window LiDAR-inertial PGO (kiss_imu/pgo) fed by a live IMU + LiDAR stream, with the
warm-start self-supervision of scripts/run_warmstart.py running beside it.

    odo = OnlineKissImu(cfg)                 # cfg: configs/warmstart.yaml (+ a sensor config) or configs/pgo.yaml
    odo.add_imu(t, gyr, acc)                 # every IMU sample, any thread order as long as stamps increase
    odo.add_scan(t, points_lidar)            # every scan, (N, 3) in the LiDAR frame
    for out in odo.poll():                   # scans whose IMU interval is complete, in order
        out.t, out.T                         # scan stamp, 4x4 pose of the IMU frame in the odometry frame

The odometry frame is the IMU frame at the first scan (as FAST-LIO's camera_init), so the first pose is the
identity; `T_world` keeps the PGO's own gravity-aligned world (roll / pitch from the static start, yaw 0).

Start (run.init: static): the first scan with at least run.init_window_s of IMU before it starts the PGO; roll and
pitch come from the mean specific force over that window (the platform is taken to be still), velocity 0.

Warm-start (cfg has a `warmstart:` block): at t0 + warmup_s the log so far gives LO pseudo-labels and the IMU and
scans seen so far become a LiveSequence; the denoiser is trained on them exactly as in run_warmstart.py (same
WarmStart code, GMM motion balancing, overlap label rounds). warmstart.mode:
    sync      train in the calling thread, then hand over at t_train + latency (latency: measured wall time or a
              fixed number of seconds of stream time); deterministic, for replaying recordings
    process   train in a child process while the PGO keeps running on the raw IMU; hand over at the first scan
              after the training has finished (the real online latency)
warmstart.adapt: false with warmstart.pretrained hands a pretrained checkpoint over at t0 + warmup_s, no training.
"""

import importlib.util
import os
import time
from collections import deque
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from kiss_imu.pgo.mapping import voxel_downsample
from kiss_imu.pgo.modules import LOModule
from kiss_imu.pgo.pipeline import SlidingWindowPGO

from .io_stream import StreamingIOModule
from .stream import LiveSequence

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _warmstart_class():
    spec = importlib.util.spec_from_file_location('kiss_imu_run_warmstart', os.path.join(ROOT, 'scripts', 'run_warmstart.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.WarmStart


@dataclass
class ScanResult:
    t: float
    T: np.ndarray                 # 4x4 IMU pose in the odometry frame (IMU frame at the first scan)
    T_world: np.ndarray           # 4x4 IMU pose in the PGO world (gravity-aligned, yaw 0 at the start)
    v_world: np.ndarray
    points: np.ndarray            # the scan in the IMU frame (range-filtered)
    rec: dict = field(default_factory=dict)
    keyframe: bool = False


def _snapshot(pgo):
    """What WarmStart._train reads from the PGO, copied so the running PGO can go on."""
    x = pgo.graph.states[pgo.graph.newest_key].copy()
    return SimpleNamespace(log=[dict(r) for r in pgo.log], smoothed=[r.copy() for r in pgo.smoothed],
                           graph=SimpleNamespace(states={0: x}, newest_key=0), estimate_bias=pgo.estimate_bias,
                           t0=float(pgo.online[0][0]))


def _train_job(cfg, cfg_path, seq, out_dir, snap, t, device):
    """Child-process entry (and the sync path): train, return the checkpoint path, window and info."""
    WarmStart = _warmstart_class()
    ws = WarmStart(cfg, cfg_path or os.path.join(ROOT, 'configs', 'warmstart.yaml'), seq, out_dir, device)
    ws.t0 = snap.t0                      # WarmStart.__call__ sets this from the PGO's first pose
    tic = time.time()
    ws._train(snap, t)
    return dict(ckpt=ws.ckpt, window=ws.window, info=ws.info, wall_s=time.time() - tic)


class OnlineKissImu:
    def __init__(self, cfg, cfg_path=None, out_dir=None, device=None, R_I_L=None, t_I_L=None, log=print):
        self.cfg, self.cfg_path, self.log_fn = cfg, cfg_path, log
        self.out_dir = out_dir or os.path.join(os.getcwd(), 'kiss_imu_online')
        self.device = device
        d = cfg.get('data', {})
        self.min_range, self.max_range = float(d.get('min_range', 1.0)), float(d.get('max_range', 100.0))
        self.scan_time_offset = float(d.get('scan_time_offset', 0.0))
        self.R_I_L = np.eye(3) if R_I_L is None else np.asarray(R_I_L, float)
        self.t_I_L = np.zeros(3) if t_I_L is None else np.asarray(t_I_L, float)
        rv = d.get('lidar_rotvec_deg')
        self.R_fix = Rotation.from_rotvec(np.radians(rv)).as_matrix() if rv else np.eye(3)
        self.io = StreamingIOModule(cfg['io'], device=device)
        self.pgo = SlidingWindowPGO(cfg, self.io, LOModule(cfg['lo']))
        self.pending = deque()
        self.started = False
        self.T0_inv = None
        r = cfg.get('run', {})
        self.init_window = float(r.get('init_window_s', 1.0))
        # warm-start state
        self.w = cfg.get('warmstart')
        self.t0 = None
        self.ws_scans, self.ws_scan_t = [], []
        if self.w and self.w.get('mode') in ('off', False):   # warmstart.mode: off (YAML: false) -> raw-IMU PGO only
            self.w = None
        self.ws_state = 'off' if not self.w else 'warmup'
        self.t_hand = None
        self._job = None
        self.info = {}

    # ------------------------------------------------------------------ input
    def add_imu(self, t, gyr, acc):
        return self.io.add(float(t), gyr, acc)

    def add_leg(self, t, v_body, spread=0.0):
        """Leg-odometry velocity of the LiDAR/IMU body point, body frame (used when cfg leg.enabled)."""
        self.pgo.add_leg(t, v_body, spread)

    def add_scan(self, t, points):
        """points (N, 3+) in the LiDAR frame; only x, y, z are used."""
        p = np.asarray(points, float)[:, :3]
        p = p[np.isfinite(p).all(1)]
        r = np.linalg.norm(p, axis=1)
        p = p[(r > self.min_range) & (r < self.max_range)]
        x = (p @ self.R_I_L.T + self.t_I_L) @ self.R_fix.T
        self.pending.append((float(t) + self.scan_time_offset, x))

    # ------------------------------------------------------------------ processing
    def poll(self, max_scans=None):
        """Process every pending scan whose IMU interval is complete; returns their ScanResults."""
        out = []
        while self.pending and (max_scans is None or len(out) < max_scans):
            t, scan = self.pending[0]
            if self.io.buf.last_t < t:              # wait for the IMU to pass the scan
                break
            self.pending.popleft()
            res = self._process(t, scan)
            if res is not None:
                out.append(res)
        return out

    def _static_init(self, t):
        ts, acc = self.io.buf.t, self.io.buf.acc
        m = (ts >= t - self.init_window) & (ts < t)
        f = acc[m].mean(0)
        R0 = Rotation.align_vectors([[0.0, 0.0, 1.0]], [f / np.linalg.norm(f)])[0].as_matrix()
        return R0

    def _process(self, t, scan):
        ts = self.io.buf.t
        if not self.started:
            if len(ts) < 2 or ts[0] > t - self.init_window:
                return None                          # not enough IMU history before this scan yet
            R0 = self._static_init(t)
            self.pgo.start(t, scan, R0, np.zeros(3), np.zeros(3))
            self.started, self.t0 = True, t
            self._keep_warmup(t, scan)
            return self._result(t, scan, keyframe=True)
        if t <= self.pgo.graph.states[self.pgo.graph.newest_key].t:
            return None                              # repeated / out-of-order scan
        self._warmstart_hook(t)
        n_kf = self.pgo.lo.map.version
        self.pgo.step(t, scan)
        self._keep_warmup(t, scan)
        return self._result(t, scan, keyframe=self.pgo.lo.map.version != n_kf)

    def _result(self, t, scan, keyframe):
        x = self.pgo.graph.states[self.pgo.graph.newest_key]
        Tw = x.T
        if self.T0_inv is None:
            self.T0_inv = np.linalg.inv(Tw)
        rec = self.pgo.log[-1] if self.pgo.log and self.pgo.log[-1]['t'] == t else {}
        return ScanResult(t, self.T0_inv @ Tw, Tw, x.v.copy(), scan, rec, keyframe)

    # ------------------------------------------------------------------ warm-start
    def _keep_warmup(self, t, scan):
        if self.ws_state == 'warmup' and self.w.get('adapt', True):
            v = float(self.w.get('store_voxel', 0.0))
            self.ws_scans.append(voxel_downsample(scan, v) if v > 0 else scan)
            self.ws_scan_t.append(t)

    def _live_sequence(self, t):
        b = self.io.buf
        n = int(np.searchsorted(b.t, t, side='right'))
        return LiveSequence('live', b.t[:n].copy(), b.gyr[:n].copy(), b.acc[:n].copy(), self.ws_scan_t, self.ws_scans)

    def _warmstart_hook(self, t):
        if self.ws_state == 'off':
            return
        w = self.w
        if self.ws_state == 'warmup' and t >= self.t0 + float(w['warmup_s']):
            if not w.get('adapt', True):
                from kiss_imu.models import load_model
                model, ck = load_model(w['pretrained'], self.device or 'cpu')
                self._ready = dict(model=model, window=ck['window'], info=dict(adapt=False, pretrained=w['pretrained']))
                self.t_hand, self.ws_state = t, 'ready'
            else:
                self._start_training(t)
        if self.ws_state == 'training' and self._job is not None and self._job.ready():
            self._collect(t)
        if self.ws_state == 'ready' and t >= self.t_hand:
            self._hand_over(t)

    def _start_training(self, t):
        w = self.w
        seq = self._live_sequence(t)
        snap = _snapshot(self.pgo)
        out = os.path.join(self.out_dir, 'warmstart')
        mode = w.get('mode', 'sync')
        self.log_fn(f'[kiss_imu] warm-up done at +{t - self.t0:.1f} s ({len(seq.scan_t)} scans, '
                    f'{len(seq.imu_t)} IMU samples): training ({mode})')
        self.ws_scans, self.ws_scan_t = [], []       # free the warm-up scans in this process
        self.info['t_train'] = t - self.t0
        if mode == 'sync':
            r = _train_job(self.cfg, self.cfg_path, seq, out, snap, t, self.device)
            lat = w.get('latency', 'measured')
            self._finish_training(r, t + (r['wall_s'] if lat == 'measured' else float(lat)))
        elif mode == 'process':
            import multiprocessing as mp
            ctx = mp.get_context('spawn')
            self._pool = ctx.Pool(1)
            self._job = self._pool.apply_async(_train_job, (self.cfg, self.cfg_path, seq, out, snap, t, self.device))
            self.ws_state = 'training'
        else:
            raise ValueError(f"warmstart.mode {mode!r} (sync | process)")

    def _collect(self, t):
        try:
            r = self._job.get()
        except Exception as e:                       # training failed: stay on the raw IMU
            self.log_fn(f'[kiss_imu] warm-start training failed ({e!r}); continuing on the raw IMU')
            self.ws_state, self.info['train_error'] = 'off', repr(e)
            self._pool.close()
            return
        self._pool.close()
        self._job = None
        self._finish_training(r, t)

    def _finish_training(self, r, t_hand):
        from kiss_imu.models import load_model
        model, ck = load_model(r['ckpt'], self.device or 'cpu')
        self._ready = dict(model=model, window=ck['window'], info=r['info'])
        self.info.update(train_wall_s=r['wall_s'], ckpt=r['ckpt'])
        self.t_hand, self.ws_state = t_hand, 'ready'
        self.log_fn(f'[kiss_imu] trained in {r["wall_s"]:.1f} s; hand-over at +{t_hand - self.t0:.1f} s')

    def _hand_over(self, t):
        w, rd = self.w, self._ready
        streams = w.get('streams') or {}
        acc_model = None
        if streams.get('acc', 'adapted') == 'pretrained' and w.get('pretrained') and w.get('adapt', True):
            from kiss_imu.models import load_model
            acc_model, _ = load_model(w['pretrained'], self.device or 'cpu')
        gyr_model = rd['model']
        if streams.get('gyr', 'adapted') == 'pretrained' and w.get('pretrained') and w.get('adapt', True):
            from kiss_imu.models import load_model
            gyr_model, _ = load_model(w['pretrained'], self.device or 'cpu')
        self.io.swap(gyr_model, rd['window'], t, self.device, noise=w.get('corrected_noise'), acc_model=acc_model)
        if w.get('bias_jump', False):
            self.pgo.bias_jump = -self.io.switch_offset
        s = float(w.get('bias_rw_scale', 1.0))
        self.io.gyr_rw, self.io.acc_rw = self.io.gyr_rw * s, self.io.acc_rw * s
        self.info.update(rd['info'] or {})
        self.info['t_switch'] = t - self.t0
        self.ws_state = 'done'
        self.log_fn(f'[kiss_imu] hand-over to the corrected IMU at +{t - self.t0:.1f} s')

    # ------------------------------------------------------------------ end
    def finish(self, out_dir=None):
        self.poll()
        if self.started:
            self.pgo.finish()
            if out_dir:
                self.pgo.save(out_dir)
        if getattr(self, '_pool', None) is not None:
            self._pool.terminate()
