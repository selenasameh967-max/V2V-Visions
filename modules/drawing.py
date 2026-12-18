"""Everything that is drawn on the video frame."""
import cv2

import config as cfg
from modules.ttc import RISK_COLORS, risk_of

YELLOW = (0, 255, 255)


def draw_zone(annotated, zone_poly, axis_p1, axis_p2):
    cv2.polylines(annotated, [zone_poly], True, (0, 0, 255), 2)
    cv2.line(annotated, axis_p1, axis_p2, YELLOW, 1)      # camera axis (CENTER)


def draw_header(annotated, frame_no, total_frames, n_ids):
    cv2.putText(
        annotated,
        f"Frame {frame_no}/{total_frames} | IDs in zone: {n_ids} | dist: {cfg.DISTANCE_METHOD}",
        (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0), 2)


def make_labels(class_name, tid, speed, direction, inside, dist, side, lateral, ttc):
    """Build the 3 text lines. Returns (label, loc_label, ttc_label, ttc_color)."""
    parts = [f"{class_name} #{tid}"]
    if speed is not None and inside:
        parts.append(f"{speed:.2f} m/s {direction}")
    if dist is not None:
        parts.append(f"{dist:.2f} m")
    label = " | ".join(parts)

    # localization goes on its own second line
    loc_label = None
    if lateral is not None:
        loc_label = f"{side} {abs(lateral):.2f} m"

    ttc_label, ttc_color = None, YELLOW
    if ttc is not None:
        ttc_label = f"TTC {ttc:.1f} s ({risk_of(ttc)})"
        ttc_color = RISK_COLORS[risk_of(ttc)]

    return label, loc_label, ttc_label, ttc_color


def draw_object(annotated, box, foot, inside, label, loc_label, ttc_label, ttc_color):
    x1, y1, x2, y2 = box

    color = (0, 255, 0) if inside else (255, 128, 0)
    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
    cv2.circle(annotated, (int(foot[0]), int(foot[1])), 4, (0, 0, 255), -1)

    # Up to 3 lines: info / localization / TTC
    text_lines = [(label, YELLOW)]
    if loc_label:
        text_lines.append((loc_label, YELLOW))
    if ttc_label:
        text_lines.append((ttc_label, ttc_color))

    n_lines = len(text_lines)
    if y1 >= 26 + 22 * (n_lines - 1):       # enough room above the box
        y_first = y1 - 8 - 22 * (n_lines - 1)
    else:                                   # near the top edge -> write under the box
        y_first = y2 + 20

    for i, (text, col) in enumerate(text_lines):
        cv2.putText(annotated, text, (x1, y_first + 22 * i),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
