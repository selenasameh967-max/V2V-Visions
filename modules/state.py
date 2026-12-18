"""Per-object information that is remembered between frames."""
import config as cfg
from modules.distance import side_of
from modules.utils import ema


class ObjectStats:
    def __init__(self):
        self.class_of = {}       # id -> class name
        self.dist_now = {}       # id -> smoothed distance (m)
        self.min_dist = {}       # id -> closest distance seen (m)
        self.lateral_now = {}    # id -> smoothed lateral offset (m), negative = left
        self.last_side = {}      # id -> LEFT / CENTER / RIGHT
        self.ttc_min = {}        # id -> shortest TTC seen (s)
        self.seen_ids = set()    # ids that were inside the road zone

    def update_distance(self, tid, d):
        if d is None:
            return
        self.dist_now[tid] = ema(self.dist_now.get(tid), d, cfg.DIST_SMOOTHING)
        self.min_dist[tid] = min(self.min_dist.get(tid, self.dist_now[tid]),
                                 self.dist_now[tid])

    def update_lateral(self, tid, lat):
        if lat is None:
            return
        self.lateral_now[tid] = ema(self.lateral_now.get(tid), lat, cfg.DIST_SMOOTHING)
        self.last_side[tid] = side_of(self.lateral_now[tid])

    def update_ttc(self, tid, ttc):
        if ttc is not None:
            self.ttc_min[tid] = min(self.ttc_min.get(tid, ttc), ttc)
