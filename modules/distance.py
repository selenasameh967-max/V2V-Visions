"""Distance to the camera and left/right localization."""
import numpy as np

import config as cfg


def distance_homography(wx, wy):
    """Distance (meters) from the object's ground point to the camera.
    DISTANCE_ON_GROUND=True  -> on the ground, to the point right under the camera.
    DISTANCE_ON_GROUND=False -> straight 3D distance from the lens (includes camera height)."""
    ground = float(np.hypot(wx - cfg.CAMERA_X_M, wy - cfg.CAMERA_Y_M))
    if cfg.DISTANCE_ON_GROUND:
        return ground
    return float(np.hypot(ground, cfg.CAMERA_HEIGHT_M))


def distance_pinhole(class_name, box_h_px):
    """Distance from box height: Z = f * real_height / height_in_pixels."""
    real_h = cfg.REAL_HEIGHT_M.get(class_name)
    if real_h is None or box_h_px < 8:
        return None
    return cfg.FOCAL_PX * real_h / box_h_px


def lateral_homography(wx):
    """Sideways offset from the camera axis (meters). Negative = left."""
    return wx - cfg.CAMERA_X_M


def lateral_pinhole(depth_m, cx_px, frame_w):
    """Sideways offset from the image center line (meters): X = Z * (u - cx) / f."""
    return depth_m * (cx_px - frame_w / 2.0) / cfg.FOCAL_PX


def side_of(offset_m):
    if offset_m < -cfg.CENTER_TOLERANCE_M:
        return "LEFT"
    if offset_m > cfg.CENTER_TOLERANCE_M:
        return "RIGHT"
    return "CENTER"


def estimate(class_name, box_h_px, foot_x, wx, wy, frame_w):
    """Return (distance_m, lateral_offset_m) using the method chosen in config."""
    if cfg.DISTANCE_METHOD == "homography":
        return distance_homography(wx, wy), lateral_homography(wx)

    d = distance_pinhole(class_name, box_h_px)
    lat = lateral_pinhole(d, foot_x, frame_w) if d is not None else None
    return d, lat
