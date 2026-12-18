"""
Streamlit app: upload a video -> (first time only) set its limits -> run the analysis.

A video is recognised by its CONTENT, so a video that was set up once
never asks for its limits again (they are saved in the profiles/ folder).

Run (from this folder):
    streamlit run app.py
"""
import os
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

import config as cfg
from modules.pipeline import process_video
from modules.profiles import (delete_profile, fingerprint, list_profiles,
                              load_profile, profile_is_valid, save_profile)
#from modules import (build_rows,process_video,
#delete_profile, fingerprint, list_profile,load_profile, profile_is_valid, save_profile)
from modules.report import build_rows

try:
    from streamlit_image_coordinates import streamlit_image_coordinates
    HAS_CLICK = True
except ImportError:
    HAS_CLICK = False

BASE = Path(__file__).resolve().parent
UPLOADS = BASE / "uploads"
PROFILES = BASE / "profiles"
OUTPUTS = BASE / "outputs"
for _d in (UPLOADS, PROFILES, OUTPUTS):
    _d.mkdir(exist_ok=True)

st.set_page_config(page_title="V2X Vision", layout="wide")

MEASURE_HELP = """\
          far edge  (corners 1 --- 2)
      1 +-----------------------+ 2
        |                       |
        |   road rectangle      |   <- length (m)
        |                       |
      4 +-----------------------+ 3
          near edge (corners 4 --- 3)
                  |
                  |  <- camera is this far BEHIND the near edge
                 [CAM]   (point on the ground under the lens)

width  = distance between corner 1 and corner 2
length = distance between corner 1 and corner 4
"""


# =========================================================
# Helpers
# =========================================================
@st.cache_resource
def defaults():
    """Snapshot of config.py before any video changes it."""
    keys = ["ROAD_WIDTH_M", "ROAD_LENGTH_M", "CAMERA_BEHIND_M", "CAMERA_HEIGHT_M",
            "MODEL_PATH", "CONF", "IMGSZ", "TRACKER", "CENTER_TOLERANCE_M",
            "DISTANCE_ON_GROUND"]
    return {k: getattr(cfg, k) for k in keys}


def read_first_frame(path):
    cap = cv2.VideoCapture(str(path))
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def preview_with_points(frame_bgr, pts):
    """First frame with the clicked corners drawn on it (RGB for Streamlit)."""
    img = frame_bgr.copy()
    w = img.shape[1]
    radius = max(4, w // 160)
    thick = max(2, w // 400)
    if len(pts) >= 2:
        cv2.polylines(img, [np.int32(pts)], len(pts) == 4, (255, 0, 0), thick)
    for i, p in enumerate(pts, 1):
        x, y = int(p[0]), int(p[1])
        cv2.circle(img, (x, y), radius, (0, 0, 255), -1)
        cv2.putText(img, str(i), (x + radius + 2, y - radius - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, max(0.6, w / 1000), (0, 255, 0), thick)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def to_browser_mp4(src, dst):
    """mp4v videos do not play inside a browser -> convert to H.264 if ffmpeg is available."""
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        subprocess.run(
            [exe, "-y", "-i", src, "-vcodec", "libx264", "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", dst],
            check=True, capture_output=True)
        return dst
    except Exception:
        return None


# =========================================================
# Setup screen (only for a video that was never set up)
# =========================================================
def setup_ui(vid, video_path, video_name, profile, D):
    frame = read_first_frame(video_path)
    if frame is None:
        st.error("Cannot read this video.")
        st.stop()
    H0, W0 = frame.shape[:2]

    if "pts" not in st.session_state:
        st.session_state["pts"] = (
            [tuple(p) for p in profile["zone_points"]] if profile else [])
    pts = st.session_state["pts"]

    left, right = st.columns([3, 2])

    # ---------------- left: click the 4 corners ----------------
    with left:
        st.subheader("1) Mark the road rectangle")
        st.caption("Click the 4 corners ON THE GROUND in this order: "
                   "1 Top-Left → 2 Top-Right → 3 Bottom-Right → 4 Bottom-Left. "
                   "It must be a real rectangle on the road.")
        disp = preview_with_points(frame, pts)

        if HAS_CLICK:
            click = streamlit_image_coordinates(
                disp, width=min(W0, 900), key=f"img_{vid}")
            if click and click.get("unix_time") != st.session_state.get("last_click"):
                st.session_state["last_click"] = click.get("unix_time")
                if len(pts) < 4:
                    scale = W0 / click["width"]
                    pts.append((int(click["x"] * scale), int(click["y"] * scale)))
                    st.rerun()
        else:
            st.image(disp, use_container_width=True)
            st.warning("Install `streamlit-image-coordinates` to click on the image "
                       "(`pip install streamlit-image-coordinates`), "
                       "or type the points manually below.")

        b1, b2, b3 = st.columns([1, 1, 2])
        if b1.button("↩ Undo", disabled=not pts, key="undo"):
            pts.pop()
            st.rerun()
        if b2.button("🗑 Reset", disabled=not pts, key="reset"):
            pts.clear()
            st.rerun()
        b3.write(f"**Points: {len(pts)}/4**")

        with st.expander("Enter the points manually (pixels)"):
            names = ["1 Top-Left", "2 Top-Right", "3 Bottom-Right", "4 Bottom-Left"]
            manual = []
            for i, name in enumerate(names):
                c1, c2 = st.columns(2)
                old = pts[i] if i < len(pts) else (0, 0)
                x = c1.number_input(f"{name} x", 0, W0, int(old[0]), key=f"mx{i}_{vid}")
                y = c2.number_input(f"{name} y", 0, H0, int(old[1]), key=f"my{i}_{vid}")
                manual.append((int(x), int(y)))
            if st.button("Use these points", key="manual_apply"):
                pts[:] = manual
                st.rerun()

    # ---------------- right: real-world limits ----------------
    with right:
        st.subheader("2) Real-world limits (meters)")
        w_def = profile["road_width_m"] if profile else D["ROAD_WIDTH_M"]
        l_def = profile["road_length_m"] if profile else D["ROAD_LENGTH_M"]
        b_def = profile["camera_behind_m"] if profile else D["CAMERA_BEHIND_M"]
        h_def = profile["camera_height_m"] if profile else D["CAMERA_HEIGHT_M"]
        centered_def = (abs(profile["camera_x_m"] - profile["road_width_m"] / 2) < 1e-6
                        if profile else True)

        width = st.number_input("Road width (m): corner 1 → corner 2",
                                min_value=0.01, value=float(w_def), step=0.05,
                                format="%.3f", key=f"w_{vid}")
        length = st.number_input("Road length (m): corner 1 → corner 4",
                                 min_value=0.01, value=float(l_def), step=0.05,
                                 format="%.3f", key=f"l_{vid}")

        st.markdown("**Camera position**")
        centered = st.checkbox("Camera is centered on the road width",
                               value=centered_def, key=f"c_{vid}")
        if centered:
            cam_x = width / 2
        else:
            x_def = profile["camera_x_m"] if profile else width / 2
            cam_x = st.number_input("Camera x (m) from the LEFT edge",
                                    value=float(x_def), step=0.05, format="%.3f",
                                    key=f"cx_{vid}")
        behind = st.number_input("Camera distance BEHIND the near edge (m)",
                                 min_value=0.0, value=float(b_def), step=0.05,
                                 format="%.3f", key=f"b_{vid}")
        height = st.number_input("Camera height above the ground (m)",
                                 min_value=0.0, value=float(h_def), step=0.05,
                                 format="%.3f", key=f"h_{vid}")

        with st.expander("How to measure"):
            st.code(MEASURE_HELP, language=None)

        if st.button("💾 Save limits & continue", type="primary",
                     disabled=len(pts) != 4, key="save"):
            save_profile(PROFILES, vid, {
                "video_name": video_name,
                "zone_points": [list(map(int, p)) for p in pts],
                "road_width_m": float(width),
                "road_length_m": float(length),
                "camera_x_m": float(cam_x),
                "camera_behind_m": float(behind),
                "camera_height_m": float(height),
            })
            for k in ("editing", "pts", "last_click"):
                st.session_state.pop(k, None)
            st.rerun()
        if len(pts) != 4:
            st.caption("Mark all 4 corners to enable saving.")


# =========================================================
# Analysis
# =========================================================
def run_analysis(vid, video_path, video_name, profile, params):
    cfg.apply(
        MODEL_PATH=str(cfg.BASE_DIR / "best.pt"), CONF=params["conf"], IMGSZ=params["imgsz"],
        TRACKER=params["tracker"], DISTANCE_ON_GROUND=params["dist_ground"],
        CENTER_TOLERANCE_M=params["center_tol"], DISTANCE_METHOD="homography",
        ROAD_WIDTH_M=profile["road_width_m"], ROAD_LENGTH_M=profile["road_length_m"],
        CAMERA_X_M=profile["camera_x_m"], CAMERA_BEHIND_M=profile["camera_behind_m"],
        CAMERA_HEIGHT_M=profile["camera_height_m"],
    )

    out_path = OUTPUTS / f"{vid}_result.mp4"
    msg_path = OUTPUTS / f"{vid}_messages.jsonl"

    progress = st.progress(0.0, text="Loading the model...")
    preview = st.empty()

    def on_progress(i, n):
        progress.progress(min(i / max(n, 1), 1.0), text=f"Frame {i}/{n}")

    def on_frame(img_bgr, i, n):
        if i % params["preview_every"] == 0:
            preview.image(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB),
                          use_container_width=True)

    try:
        result = process_video(
            str(video_path), [tuple(p) for p in profile["zone_points"]], str(out_path),
            message_file=str(msg_path), progress_cb=on_progress, frame_cb=on_frame,
            show_window=False, echo_messages=False)
    except Exception as e:                      # model not found, bad video, ...
        progress.empty()
        preview.empty()
        st.error(f"Analysis failed: {e}")
        return

    preview.empty()
    progress.progress(1.0, text="Done")

    browser_video = None
    if out_path.exists():
        with st.spinner("Preparing the video for the browser..."):
            browser_video = to_browser_mp4(str(out_path), str(OUTPUTS / f"{vid}_web.mp4"))

    st.session_state["result"] = {
        "vid": vid,
        "name": video_name,
        "rows": build_rows(result["speed_est"], result["stats"]),
        "frames": result["frames"],
        "fps": result["fps"],
        "raw_video": str(out_path),
        "browser_video": browser_video,
        "jsonl": str(msg_path),
    }


def show_result(vid):
    res = st.session_state.get("result")
    if not res or res["vid"] != vid:
        return

    st.divider()
    st.subheader("Results")
    m1, m2, m3 = st.columns(3)
    m1.metric("Objects tracked", len(res["rows"]))
    m2.metric("Frames", res["frames"])
    m3.metric("FPS", f"{res['fps']:.1f}")

    if res["rows"]:
        st.dataframe(pd.DataFrame(res["rows"]), hide_index=True, use_container_width=True)
    else:
        st.info("No object was tracked inside the road zone. "
                "Try a lower confidence, or check the limits of this video.")

    # ---- video ----
    if res["browser_video"] and os.path.exists(res["browser_video"]):
        st.video(res["browser_video"])
    elif os.path.exists(res["raw_video"]):
        st.info("To play the result inside this page install ffmpeg support: "
                "`pip install imageio-ffmpeg`. You can still download the video below.")

    d1, d2 = st.columns(2)
    if os.path.exists(res["raw_video"]):
        with open(res["raw_video"], "rb") as f:
            d1.download_button("⬇ Download annotated video", f.read(),
                               file_name=f"{Path(res['name']).stem}_result.mp4",
                               mime="video/mp4")
    if os.path.exists(res["jsonl"]):
        with open(res["jsonl"], "rb") as f:
            raw = f.read()
        d2.download_button("⬇ Download JSON messages (.jsonl)", raw,
                           file_name=f"{Path(res['name']).stem}_messages.jsonl",
                           mime="application/json")
        lines = raw.decode("utf-8").splitlines()
        with st.expander(f"JSON messages ({len(lines)} messages, first 100 shown)"):
            st.code("\n".join(lines[:100]) or "(no messages)", language="json")


# =========================================================
# Page
# =========================================================
def main():
    D = defaults()

    # ---------------- sidebar ----------------
    st.sidebar.header("Detection settings")
    model_path = st.sidebar.text_input("Model path", D["MODEL_PATH"])
    conf = st.sidebar.slider("Confidence (conf)", 0.05, 0.90, float(D["CONF"]), 0.05)
    sizes = [320, 480, 640, 960, 1280]
    imgsz = st.sidebar.selectbox(
        "Image size (imgsz)", sizes,
        index=sizes.index(D["IMGSZ"]) if D["IMGSZ"] in sizes else 3)
    tracker = st.sidebar.text_input("Tracker yaml", D["TRACKER"])
    dist_ground = st.sidebar.checkbox("Distance on the ground (ignore camera height)",
                                      value=bool(D["DISTANCE_ON_GROUND"]))
    center_tol = st.sidebar.number_input("CENTER tolerance (m)", 0.01, 5.0,
                                         float(D["CENTER_TOLERANCE_M"]), 0.01)
    preview_every = st.sidebar.slider("Live preview every N frames", 1, 30, 3)
    params = dict(model_path=model_path, conf=conf, imgsz=int(imgsz), tracker=tracker,
                  dist_ground=dist_ground, center_tol=center_tol,
                  preview_every=preview_every)

    with st.sidebar.expander("Saved setups (videos already known)"):
        items = list_profiles(PROFILES)
        if not items:
            st.caption("None yet.")
        for v, p in items:
            c1, c2 = st.columns([4, 1])
            c1.caption(f"{p.get('video_name', '?')} · {v[:6]}")
            if c2.button("🗑", key=f"del_{v}", help="Forget the limits of this video"):
                delete_profile(PROFILES, v)
                st.rerun()

    # ---------------- upload ----------------
    st.title("🚗 V2X Vision: speed, distance, localization & TTC")
    uploaded = st.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv"])
    if uploaded is None:
        st.info("Upload a video to start. A video you used before is recognised "
                "automatically and its limits are not asked again.")
        st.stop()

    data = uploaded.getvalue()
    vid = fingerprint(data)
    video_name = uploaded.name
    video_path = UPLOADS / f"{vid}{Path(video_name).suffix.lower() or '.mp4'}"
    if not video_path.exists():
        video_path.write_bytes(data)

    if st.session_state.get("vid") != vid:          # a different video -> reset the state
        for k in ("pts", "last_click", "editing", "result"):
            st.session_state.pop(k, None)
        st.session_state["vid"] = vid

    profile = load_profile(PROFILES, vid)
    if profile is not None and not profile_is_valid(profile):
        profile = None
    editing = st.session_state.get("editing", False)

    # ---------------- NEW video (or editing): ask for the limits ----------------
    if profile is None or editing:
        if profile is None:
            st.warning("🆕 New video: set its limits once. They will be remembered.")
        else:
            st.info("✏️ Editing the saved limits of this video.")
        setup_ui(vid, video_path, video_name, profile, D)
        st.stop()

    # ---------------- KNOWN video: limits already saved ----------------
    st.success("✅ Known video: its limits are saved, so the setup is skipped.")
    frame = read_first_frame(video_path)

    c1, c2 = st.columns([2, 3])
    with c1:
        if frame is not None:
            st.image(preview_with_points(frame, profile["zone_points"]),
                     caption="Saved road zone", use_container_width=True)
    with c2:
        st.dataframe(pd.DataFrame({
            "Limit": ["Road width (m)", "Road length (m)", "Camera x from left (m)",
                      "Camera behind near edge (m)", "Camera height (m)", "Saved at"],
            "Value": [profile["road_width_m"], profile["road_length_m"],
                      round(profile["camera_x_m"], 3), profile["camera_behind_m"],
                      profile["camera_height_m"], profile.get("saved_at", "")],
        }).astype(str), hide_index=True, use_container_width=True)

        b1, b2 = st.columns(2)
        run = b1.button("▶ Run analysis", type="primary", key="run")
        if b2.button("✏️ Edit limits", key="edit"):
            st.session_state["editing"] = True
            st.session_state.pop("pts", None)
            st.rerun()

    if run:
        st.session_state.pop("result", None)
        run_analysis(vid, video_path, video_name, profile, params)

    show_result(vid)


main()
