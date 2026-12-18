"""Road-zone selection: click 4 corners, save them, load them next time."""
import json
import os

import cv2
import numpy as np


def select_zone(frame):
    title = "Select road zone"
    pts = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((x, y))

    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(title, on_mouse)

    lines = [
        "Click 4 road corners: 1 Top-Left, 2 Top-Right, 3 Bottom-Right, 4 Bottom-Left",
        "ENTER confirm | R reset | ESC cancel",
    ]

    while True:
        view = frame.copy()
        for i, text in enumerate(lines):
            cv2.putText(view, text, (12, 26 + i * 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        for i, p in enumerate(pts, 1):
            cv2.circle(view, p, 6, (0, 0, 255), -1)
            cv2.putText(view, str(i), (p[0] + 8, p[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        if len(pts) >= 2:
            cv2.polylines(view, [np.int32(pts)], len(pts) == 4, (255, 0, 0), 2)

        cv2.imshow(title, view)
        key = cv2.waitKey(20) & 0xFF

        if key == 27:
            cv2.destroyWindow(title)
            raise SystemExit("Selection cancelled.")
        if key == ord("r"):
            pts.clear()
        if len(pts) == 4 and key in (13, 32):
            break

    cv2.destroyWindow(title)
    return pts


def load_or_select_zone(frame, points_file):
    """Load the 4 saved corners, or ask the user to click them (and save them)."""
    if os.path.exists(points_file):
        with open(points_file) as f:
            pts = [tuple(p) for p in json.load(f)]
        if len(pts) == 4:
            print(f"Loaded zone from {points_file} (delete it to select again).")
            return pts
    pts = select_zone(frame)
    with open(points_file, "w") as f:
        json.dump(pts, f)
    print(f"Saved zone to {points_file}")
    return pts
