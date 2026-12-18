"""Final report printed when the video ends."""
import numpy as np

import config as cfg
from modules.ttc import risk_of


def print_summary(speed_est, stats):
    class_of = stats.class_of

    print("\nProcessing completed!")
    print(f"Objects seen in the zone: {len(stats.seen_ids)}")

    print("\nMedian speed per object:")
    measured = 0
    for tid in sorted(speed_est.log):
        vals = speed_est.log[tid]
        if len(vals) < 3:
            continue
        measured += 1
        print(f"  #{tid:<4} {class_of[tid]:<13} {np.median(vals):6.2f} km/h "
              f"(max {max(vals):.2f}, {len(vals)} samples, {speed_est.direction[tid]})")
    if measured == 0:
        print("  No object stayed in the zone long enough to be measured.")

    if cfg.DISTANCE_METHOD == "homography" and cfg.DISTANCE_ON_GROUND:
        print("\nClosest ground distance per object (from the point under the camera):")
    else:
        print(f"\nClosest distance to the camera per object ({cfg.DISTANCE_METHOD}):")
    if not stats.min_dist:
        print("  No distance measured.")
    for tid in sorted(stats.min_dist):
        print(f"  #{tid:<4} {class_of[tid]:<13} {stats.min_dist[tid]:.2f} m")

    print("\nLast known position relative to the camera axis:")
    if not stats.last_side:
        print("  No position measured.")
    for tid in sorted(stats.last_side):
        print(f"  #{tid:<4} {class_of[tid]:<13} {stats.last_side[tid]:<6} "
              f"{abs(stats.lateral_now[tid]):.2f} m")

    print("\nShortest time-to-collision per object (only while CENTER and approaching):")
    if not stats.ttc_min:
        print("  No TTC computed.")
    for tid in sorted(stats.ttc_min):
        print(f"  #{tid:<4} {class_of[tid]:<13} {stats.ttc_min[tid]:.2f} s "
              f"({risk_of(stats.ttc_min[tid])})")

    print(f"\nOutput video: {cfg.OUTPUT_PATH}")
    if cfg.MESSAGE_FILE:
        print(f"Live messages saved to: {cfg.MESSAGE_FILE}")
