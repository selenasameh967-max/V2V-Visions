"""
The whole video-processing loop.
Used by main.py (OpenCV window) and by app.py (Streamlit).
"""
import cv2
from ultralytics import YOLO

import config as cfg

'''from modules import (
                                  estimate,
                                  draw_header, draw_object, draw_zone, make_labels,
                                  RoadPlane,
                                  MessageWriter, make_object,
                                  SpeedEstimator,
                                  ObjectStats,
                                  compute_ttc
)'''

from .distance import estimate
from .drawing import draw_header, draw_object, draw_zone, make_labels
from .geometry import RoadPlane
from .messages import MessageWriter, make_object
from .speed import SpeedEstimator
from .state import ObjectStats
from .ttc import compute_ttc
from .zone import load_or_select_zone

def process_video(video_path, zone_pts, output_path, message_file=None,
                  progress_cb=None, frame_cb=None, show_window=False,
                  echo_messages=True):
    """
    video_path    : input video
    zone_pts      : the 4 clicked corners (TL, TR, BR, BL) in pixels
    output_path   : annotated output video
    message_file  : .jsonl with one JSON message per frame (None = cfg.MESSAGE_FILE, "" = off)
    progress_cb   : progress_cb(frame_no, total_frames)
    frame_cb      : frame_cb(annotated_bgr, frame_no, total_frames)
    show_window   : show the OpenCV window (press Q to quit)
    echo_messages : print every JSON message in the terminal
    Returns a dict with the speed estimator, the stats and some info.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    road = RoadPlane(zone_pts)
    axis_p1, axis_p2 = road.camera_axis_line(frame_w, frame_h)

    model = YOLO(cfg.MODEL_PATH)     # a NEW model per video: the tracker state must start empty
    print("Model classes:", model.names)

    writer = cv2.VideoWriter(
        output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (frame_w, frame_h)
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Could not create the output video.")

    speed_est = SpeedEstimator()
    stats = ObjectStats()
    messages = MessageWriter(message_file, echo=echo_messages)
    resolved_message_file = cfg.MESSAGE_FILE if message_file is None else message_file

    frame_no = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            t = frame_no / fps
            frame_no += 1

            result = model.track(
                frame, imgsz=cfg.IMGSZ, conf=cfg.CONF, iou=cfg.IOU, classes=cfg.CLASSES,
                tracker=cfg.TRACKER, persist=True, verbose=False,
            )[0]

            annotated = frame.copy()
            draw_zone(annotated, road.zone_poly, axis_p1, axis_p2)

            frame_objects = []                 # data of every object in THIS frame
            boxes = result.boxes
            if boxes is not None and boxes.id is not None:
                xyxy = boxes.xyxy.cpu().numpy()
                ids = boxes.id.int().cpu().tolist()
                cls_ids = boxes.cls.int().cpu().tolist()

                for box, tid, cid in zip(xyxy, ids, cls_ids):
                    x1, y1, x2, y2 = map(int, box)
                    foot = ((x1 + x2) / 2.0, float(y2))     # bottom-center = ground contact
                    class_name = model.names[cid]

                    inside = road.contains(foot)

                    # The homography is only trustworthy inside the road zone.
                    if not inside and cfg.DISTANCE_METHOD == "homography":
                        continue

                    stats.class_of[tid] = class_name
                    wx, wy = road.to_world(*foot)

                    # Distance + localization
                    d, lat = estimate(class_name, y2 - y1, foot[0], wx, wy, frame_w)
                    stats.update_distance(tid, d)
                    stats.update_lateral(tid, lat)

                    # Speed (only inside the road zone)
                    if inside:
                        stats.seen_ids.add(tid)
                        speed_est.update(tid, t, wx, wy)

                    speed = speed_est.speed.get(tid)
                    direction = speed_est.direction.get(tid)
                    dist = stats.dist_now.get(tid)
                    side = stats.last_side.get(tid)
                    lateral = stats.lateral_now.get(tid)

                    # Time To Collision
                    ttc = compute_ttc(inside, speed, direction, side, wy, d)
                    stats.update_ttc(tid, ttc)

                    # Draw + collect the data for the JSON message
                    label, loc_label, ttc_label, ttc_color = make_labels(
                        class_name, tid, speed, direction, inside, dist, side, lateral, ttc)
                    draw_object(annotated, (x1, y1, x2, y2), foot, inside,
                                label, loc_label, ttc_label, ttc_color)

                    frame_objects.append(make_object(
                        tid, class_name, inside, speed, direction, dist, side, lateral, ttc))

            messages.send(frame_no, t, frame_objects)
            draw_header(annotated, frame_no, total_frames, len(stats.seen_ids))
            writer.write(annotated)

            if progress_cb:
                progress_cb(frame_no, total_frames)
            if frame_cb:
                frame_cb(annotated, frame_no, total_frames)
            if show_window:
                cv2.imshow("Speed + distance estimation", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        writer.release()
        if show_window:
            cv2.destroyAllWindows()
        messages.close()

    return {
        "speed_est": speed_est,
        "stats": stats,
        "frames": frame_no,
        "fps": fps,
        "output_path": output_path,
        "message_file": resolved_message_file,
    }
