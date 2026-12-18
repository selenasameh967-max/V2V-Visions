"""Final results as a list of rows (for a table)."""
import numpy as np

from modules.ttc import risk_of
from modules.utils import rnd



def build_rows(speed_est, stats):
    rows = []
    for tid in sorted(stats.class_of):
        vals = speed_est.log.get(tid, [])
        measured = len(vals) >= 3
        ttc = stats.ttc_min.get(tid)
        rows.append({
            "id": int(tid),
            "class": stats.class_of[tid],
            "speed_median_m/s": rnd(np.median(vals)) if measured else None,
            "speed_max_m/s": rnd(max(vals)) if measured else None,
            "direction": speed_est.direction.get(tid) if measured else None,
            "closest_distance_m": rnd(stats.min_dist.get(tid)),
            "last_position": stats.last_side.get(tid),
            "last_offset_m": rnd(stats.lateral_now.get(tid)),
            "shortest_ttc_s": rnd(ttc),
            "risk": risk_of(ttc),
        })
    return rows
