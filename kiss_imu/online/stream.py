"""Growing IMU / scan buffers for online use, and a Sequence view of what has been seen so far.

The offline code (IOModule, Trainer, label selection) reads a `Sequence`: imu_t / gyr / acc arrays, scan_t and
scan(i), plus the label / GT helpers. `LiveSequence` is that object built from the stream instead of a dataset
directory, so the warm-start training runs on exactly the data an online system has at the time it trains.
"""

import copy

import numpy as np

from kiss_imu.data.profiles import get_profile
from kiss_imu.data.sequence import Sequence


class Growing:
    """Append-only (n, d) float64 array with amortised O(1) appends; `view` is the filled part."""

    def __init__(self, dim, cap=4096):
        self.buf = np.empty((cap, dim)) if dim else np.empty(cap)
        self.n = 0

    def append(self, row):
        if self.n == len(self.buf):
            self.buf = np.concatenate([self.buf, np.empty_like(self.buf)])
        self.buf[self.n] = row
        self.n += 1

    @property
    def view(self):
        return self.buf[:self.n]

    def __len__(self):
        return self.n


class ImuBuffer:
    """Time-ordered IMU samples (stamps strictly increasing; repeated or regressed stamps are dropped)."""

    def __init__(self):
        self._t, self._g, self._a = Growing(0), Growing(3), Growing(3)
        self.n_dropped = 0

    def add(self, t, gyr, acc):
        if self._t.n and t <= self._t.buf[self._t.n - 1]:
            self.n_dropped += 1
            return False
        g, a = np.asarray(gyr, float), np.asarray(acc, float)
        if not (np.isfinite(t) and np.all(np.isfinite(g)) and np.all(np.isfinite(a))):
            self.n_dropped += 1
            return False
        self._t.append(t)
        self._g.append(g)
        self._a.append(a)
        return True

    @property
    def t(self):
        return self._t.view

    @property
    def gyr(self):
        return self._g.view

    @property
    def acc(self):
        return self._a.view

    @property
    def last_t(self):
        return self._t.buf[self._t.n - 1] if self._t.n else -np.inf

    def __len__(self):
        return len(self._t)

    @property
    def rate(self):
        return 1.0 / np.median(np.diff(self.t)) if len(self) > 1 else float('nan')


class LiveSequence(Sequence):
    """A Sequence over in-memory data (IMU arrays + scans in the IMU frame); no dataset directory, no GT.
    `scan_files` holds the scans themselves, so Sequence.until() truncates them as it does the files."""

    def __init__(self, name, imu_t, gyr, acc, scan_t, scans):
        self.root, self.name, self.dir = None, name, None
        self.imu_t, self.gyr, self.acc = np.asarray(imu_t, float), np.asarray(gyr, float), np.asarray(acc, float)
        self.scan_t = np.asarray(scan_t, float)
        self.scan_files = list(scans)
        self.gt_t = self.gt_R = self.gt_p = None
        self.invalid_t, self.anchor_t, self.label_q = np.zeros(0), None, None
        self.n_despiked = {}
        self.R_sa, self.p_sa, self.R_fix = np.eye(3), np.zeros(3), np.eye(3)
        self.profile = get_profile('generic')       # labels are already in the IMU frame: no re-orientation

    def scan(self, i):
        return self.scan_files[i]

    def copy(self):
        return copy.copy(self)
