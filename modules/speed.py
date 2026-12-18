"""Speed estimation from the movement of each tracked ID on the road plane."""
from collections import defaultdict, deque

import numpy as np

import config as cfg
from modules.utils import ema


class SpeedEstimator:
    def __init__(self):
        self.history = defaultdict(deque)   # id -> [(t, world_x, world_y), ...]
        self.speed = {}                     # id -> smoothed speed (m/s)
        self.direction = {}                 # id -> "toward" / "away"
        self.log = defaultdict(list)        # id -> all speeds (for the final summary)

    def update(self, tid, t, wx, wy):
        """Add one position (only call it for objects inside the road zone)."""
        hist = self.history[tid]
        hist.append((t, wx, wy))
        while hist and t - hist[0][0] > cfg.WINDOW_SEC:
            hist.popleft()

        if len(hist) < cfg.MIN_SAMPLES:
            return

        t0, x0, y0 = hist[0]
        t1, x1, y1 = hist[-1]
        dt = t1 - t0
        if dt < 0.5 * cfg.WINDOW_SEC:
            return

        if cfg.LONGITUDINAL_ONLY:
            dist_moved = abs(y1 - y0)
        else:
            dist_moved = float(np.hypot(x1 - x0, y1 - y0))

        raw = dist_moved / dt 
        if raw > cfg.MAX_SPEED_KMH/3.6:
            return

        self.speed[tid] = ema(self.speed.get(tid), raw, cfg.SMOOTHING)
        self.log[tid].append(self.speed[tid])
        # y grows from top (far) to bottom (near) of the clicked zone
        self.direction[tid] = "toward" if (y1 - y0) > 0 else "away"
