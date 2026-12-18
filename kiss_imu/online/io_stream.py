"""Streaming inertial odometry module: IOModule's interface (preintegrate / swap / noise / bias random walk) over an
IMU stream that grows while the PGO runs.

Correction (after swap): the same causal windowing as io_module.causal_correction. Windows of the model length L
end on the grid L, L + hop, L + 2 hop, ...; each keeps its last `hop` samples (the first keeps all L). A grid
window is run once, when its last sample has arrived, and its output is cached. Samples after the newest
complete grid window are corrected by a provisional window ending at the newest sample (as causal_correction does
for the tail of a sequence); they are recomputed by their grid window once it is complete. Only the provisional
tail used by the scan being processed can differ from the offline run, by at most `hop` samples.

Per-sample variance (io.sample_var) is computed on the stream actually used (raw before the swap, corrected
after), over a trailing slice that covers the averaging window, so it equals the offline values.
"""

import numpy as np
import torch

from kiss_imu.imu.noise import diff_var
from kiss_imu.imu.preintegration import preintegrate

from .stream import ImuBuffer


class StreamingIOModule:
    def __init__(self, cfg, buf=None, device=None):
        self.buf = buf if buf is not None else ImuBuffer()
        self.mode = 'raw'
        self.gyr_noise, self.acc_noise = cfg['gyr_noise'], cfg['acc_noise']
        self.gyr_rw, self.acc_rw = cfg['gyr_bias_rw'], cfg['acc_bias_rw']
        self.cov_scale = cfg.get('cov_scale', 1.0)
        self._sv = cfg.get('sample_var') or {}
        self.device = device
        self.t_switch, self.k_switch = None, None
        self.switch_offset = np.zeros(6)
        self._models = None                 # (gyr model, acc model or None)
        self._L = self._hop = None
        self._cache = {}                    # grid end e -> (gyr (L, 3), acc (L, 3)) corrected window output

    # ------------------------------------------------------------------ stream
    def add(self, t, gyr, acc):
        return self.buf.add(t, gyr, acc)

    @property
    def ts(self):
        return self.buf.t

    # ------------------------------------------------------------------ correction
    def _grid_end(self, x):
        L, h = self._L, self._hop
        return L if x < L else L + int(np.ceil((x + 1 - L) / h)) * h

    @torch.no_grad()
    def _run(self, ends, n_avail):
        """Corrected (gyr, acc) of the windows ending at `ends` (each <= n_avail)."""
        L = self._L
        g = torch.tensor(self.buf.gyr[:n_avail], dtype=torch.float32)
        a = torch.tensor(self.buf.acc[:n_avail], dtype=torch.float32)
        G = torch.stack([g[e - L:e] for e in ends]).to(self.device)
        A = torch.stack([a[e - L:e] for e in ends]).to(self.device)
        gm, am = self._models
        out = gm(G, A)
        gc, ac = out['gyr'].double().cpu().numpy(), out['acc'].double().cpu().numpy()
        if am is not None:
            ac = am(G, A)['acc'].double().cpu().numpy()
        return gc, ac

    def _corrected(self, a, b):
        """Corrected samples for indices [a, b) (all >= 0, b <= len(buf)); needs len(buf) >= L."""
        N, L = len(self.buf), self._L
        out_g, out_a = np.empty((b - a, 3)), np.empty((b - a, 3))
        idx = np.arange(a, b)
        ends = np.array([self._grid_end(x) for x in idx])
        complete = ends <= N
        new = sorted({int(e) for e in ends[complete]} - set(self._cache))
        if new:
            gc, ac = self._run(new, N)
            for n, e in enumerate(new):
                self._cache[e] = (gc[n], ac[n])
        for e in np.unique(ends[complete]):
            m = complete & (ends == e)
            g, ac = self._cache[int(e)]
            pos = L - (int(e) - idx[m])                 # position of each sample inside its window
            out_g[m], out_a[m] = g[pos], ac[pos]
        if (~complete).any():                           # provisional window ending at the newest sample
            gc, ac = self._run([N], N)
            pos = L - (N - idx[~complete])
            out_g[~complete], out_a[~complete] = gc[0][pos], ac[0][pos]
        return out_g, out_a

    def stream(self, a, b):
        """(ts, gyr, acc) of indices [a, b) of the stream in use."""
        ts, g, ac = self.buf.t[a:b], self.buf.gyr[a:b].copy(), self.buf.acc[a:b].copy()
        if self.k_switch is not None and b > self.k_switch:
            c0 = max(a, self.k_switch)
            cg, ca = self._corrected(c0, b)
            g[c0 - a:], ac[c0 - a:] = cg, ca
        return ts, g, ac

    def swap(self, model, window, t_switch, device=None, hop=None, noise=None, acc_model=None):
        """Use the denoiser's corrected stream from t_switch on (see io_module.IOModule.swap)."""
        self.device = device or self.device or ('cuda' if torch.cuda.is_available() else 'cpu')
        if abs(window['rate'] - self.buf.rate) > 0.05 * window['rate']:
            raise ValueError(f"model trained at {window['rate']:.0f} Hz, stream is {self.buf.rate:.0f} Hz")
        self._models = (model.to(self.device).eval(), None if acc_model is None else acc_model.to(self.device).eval())
        self._L, self._hop = int(window['L']), int(hop or window['K'])
        if len(self.buf) < self._L:
            raise ValueError(f'stream shorter ({len(self.buf)}) than the model window ({self._L})')
        self._cache = {}
        k = int(np.searchsorted(self.buf.t, t_switch))
        k0 = int(np.searchsorted(self.buf.t, t_switch - 10.0))
        if k > k0:
            cg, ca = self._corrected(k0, k)
            self.switch_offset = np.r_[(self.buf.gyr[k0:k] - cg).mean(0), (self.buf.acc[k0:k] - ca).mean(0)]
        else:
            self.switch_offset = np.zeros(6)
        if noise:
            self.gyr_noise = noise.get('gyr', self.gyr_noise)
            self.acc_noise = noise.get('acc', self.acc_noise)
        self.mode, self.t_switch, self.k_switch = 'switched', float(t_switch), k

    # ------------------------------------------------------------------ preintegration
    def preintegrate(self, t0, t1, bg, ba):
        ts = self.buf.t
        k0 = max(int(np.searchsorted(ts, t0, side='right')) - 1, 0)
        k1 = min(int(np.searchsorted(ts, t1, side='left')), len(ts))
        gv = av = None
        if self._sv.get('enabled'):
            win, order = float(self._sv.get('win_s', 0.1)), int(self._sv.get('order', 1))
            n = max(int(round(win * self.buf.rate)), 1) if len(ts) > 1 else 1
            s = max(k0 - n - order - 2, 0)
            t_, g_, a_ = self.stream(s, k1)
            sensors = self._sv.get('sensors', ['gyr', 'acc'])
            if 'gyr' in sensors:
                gv = diff_var(t_, g_, self.gyr_noise, win, order)[k0 - s:]
            if 'acc' in sensors:
                av = diff_var(t_, a_, self.acc_noise, win, order)[k0 - s:]
            t_, g_, a_ = t_[k0 - s:], g_[k0 - s:], a_[k0 - s:]
        else:
            t_, g_, a_ = self.stream(k0, k1)
        return preintegrate(t_, g_, a_, t0, t1, bg, ba, self.gyr_noise, self.acc_noise, gv, av)
