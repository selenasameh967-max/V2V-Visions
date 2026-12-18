"""Time To Collision (only for an object in the CENTER coming toward the camera)."""
import config as cfg

RISK_COLORS = {                      # BGR
    "HIGH": (0, 0, 255),
    "MEDIUM": (0, 165, 255),
    "LOW": (0, 255, 0),
}


def risk_of(ttc):
    if ttc is None:
        return None
    if ttc < cfg.TTC_HIGH_S:
        return "HIGH"
    if ttc < cfg.TTC_MEDIUM_S:
        return "MEDIUM"
    return "LOW"


def compute_ttc(inside, speed_mps, direction, side, wy, d):
    """TTC = gap to the camera / closing speed. Returns seconds or None."""
    if not (inside and speed_mps is not None
            and direction == "toward" and side == "CENTER"):
        return None

    closing_mps = speed_mps 
    # ground gap along the road (NOT the 3D distance that includes camera height)
    gap_m = (cfg.CAMERA_Y_M - wy) if cfg.DISTANCE_METHOD == "homography" else d

    if gap_m is None or gap_m <= 0 or closing_mps < cfg.TTC_MIN_SPEED_MPS:
        return None

    ttc = gap_m / closing_mps
    return None if ttc > cfg.TTC_MAX_S else ttc
