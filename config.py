"""
All settings of the project in ONE place.
Change values here only - the other files just read them.
"""
from pathlib import Path
# =========================================================
# Files
# =========================================================
VIDEO_PATH = r"D:\Graduation Project\AI Layer\Testing\V2V.mp4"
OUTPUT_PATH = r"D:\Graduation Project\AI Layer\Testing\v2v-result.mp4"
POINTS_FILE = "zone_points.json"      # delete this file to select the zone again

# =========================================================
# Detection + tracking
# =========================================================
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best.pt"
TRACKER = "my_bytetrack.yaml"         # must be next to main.py (or use "bytetrack.yaml")
IMGSZ = 960
CONF = 0.1                            # low on purpose: the tracker filters with its own thresholds
IOU = 0.5

# Your custom model classes (check with print(model.names))
CLASSES = [0, 1, 2, 3, 4]
# COCO model: CLASSES = [2, 3, 5, 7]   (car, motorcycle, bus, truck)

# =========================================================
# Road zone (the rectangle you click on)
# Corner order: Top-Left, Top-Right, Bottom-Right, Bottom-Left
#   width  = distance Top-Left -> Top-Right   (across the road)
#   length = distance Top-Left -> Bottom-Left (along the road)
# =========================================================
ROAD_WIDTH_M = 0.8
ROAD_LENGTH_M = 2

# =========================================================
# Speed
# =========================================================
WINDOW_SEC = 1.0          # speed is measured over the last second
MIN_SAMPLES = 5           # minimum points before a speed is shown
SMOOTHING = 0.7           # 0 = no smoothing, closer to 1 = smoother
MAX_SPEED_KMH = 250.0     # anything above is treated as a tracking glitch

# True  -> use only movement along the road (more accurate on straight roads)
# False -> use full distance on the road plane (also counts sideways jitter)
LONGITUDINAL_ONLY = True

# =========================================================
# Distance to camera
# =========================================================
DISTANCE_METHOD = "homography"     # "homography" or "pinhole"
DIST_SMOOTHING = 0.6               # smoothing of the displayed distance

# --- Method 1: homography -----------------------------------
# Camera position in the same meter coordinates as the road zone:
#   x = 0 at the left side, ROAD_WIDTH_M at the right side
#   y = 0 at the top (far) edge, ROAD_LENGTH_M at the bottom (near) edge
# MEASURE these with a tape measure.
CAMERA_X_M = ROAD_WIDTH_M / 2      # camera centered on the zone by default
CAMERA_BEHIND_M = 0.6              # how far BEHIND the near (bottom) edge the camera stands
CAMERA_HEIGHT_M = 1.0              # camera height above the ground
CAMERA_Y_M = ROAD_LENGTH_M + CAMERA_BEHIND_M   # (computed) camera position along the road

# True  -> distance is measured ON THE GROUND, from the point under the camera (ignores camera height)
# False -> straight 3D distance from the camera lens (adds CAMERA_HEIGHT_M)
DISTANCE_ON_GROUND = True

# --- Method 2: pinhole --------------------------------------
# FOCAL_PX = box_height_px * known_distance_m / real_height_m
FOCAL_PX = 800.0
REAL_HEIGHT_M = {                  # approximate real height of each class, in meters
    "person": 1.7,
    "pedestrians": 1.7,
    "car": 1.5,
    "truck": 3.0,
    "motorcycle": 1.4,
    "Animal": 0.5,
    "Vehicle_Robot": 0.3,          # MEASURE your robot's real height
}

# =========================================================
# Localization (LEFT / CENTER / RIGHT of the camera axis)
# lateral offset: negative = left, positive = right (as seen in the image)
# =========================================================
CENTER_TOLERANCE_M = 0.10          # |offset| below this is called CENTER

# =========================================================
# Live JSON message (one per frame, with timestamp)
# =========================================================
MESSAGE_EVERY_N_FRAMES = 6        # 1 = every frame, 5 = every 5th frame, 0 = off
MESSAGE_FILE = "v2x_messages.jsonl"  # one JSON message per line ("" = do not save)
SEND_EMPTY_MESSAGES = False        # True = also send frames with no object

# =========================================================
# Time To Collision (TTC) - only for an object in the CENTER coming toward the camera
# =========================================================
TTC_MIN_SPEED_MPS = 0.05           # slower than this (m/s) = treated as not approaching
TTC_MAX_S = 30.0                   # ignore TTC values larger than this
TTC_HIGH_S = 3.0                   # TTC below this  -> HIGH risk
TTC_MEDIUM_S = 5.0                 # TTC below this  -> MEDIUM risk, otherwise LOW

def apply(**kwargs):
    """Update project settings dynamically."""
    for key, value in kwargs.items():
        if key not in globals():
            raise AttributeError(f"Unknown config setting: {key}")

        globals()[key] = value
