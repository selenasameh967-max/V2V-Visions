"""
Vehicle speed + distance + localization + TTC (fixed camera)
YOLO + tracker + perspective transform.

Run (from this folder):
    python main.py

Settings are in config.py, the building blocks are in modules/.
Keys inside the point selector:  left click = add point | R = reset | ENTER = confirm | ESC = cancel
Key inside the video window:     Q = quit
"""
import cv2
from ultralytics import YOLO

import config as cfg
from modules.distance import estimate
from modules.drawing import draw_header, draw_object, draw_zone, make_labels
from modules.geometry import RoadPlane
from modules.messages import MessageWriter, make_object
from modules.speed import SpeedEstimator
from modules.state import ObjectStats
from modules.ttc import compute_ttc
from modules.zone import load_or_select_zone

def main():
    # ---------------------------------------------------------
    # Open the video
    # ---------------------------------------------------------
    cap = cv2.VideoCapture(cfg.VIDEO_PATH)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {cfg.VIDEO_PATH}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    ok, first_frame = cap.read()
    if not ok:
        raise SystemExit("Cannot read the first frame.")
    print(f"Video: {frame_w}x{frame_h} | {fps:.2f} FPS | {total_frames} frames")

    # ---------------------------------------------------------
    # Road zone + perspective transform
    # ---------------------------------------------------------
    zone_pts = load_or_select_zone(first_frame, cfg.POINTS_FILE)
    road = RoadPlane(zone_pts)
    axis_p1, axis_p2 = road.camera_axis_line(frame_w, frame_h)

    # ---------------------------------------------------------
    # Model, output video, state
    # ---------------------------------------------------------
    model = YOLO(cfg.MODEL_PATH)
    print("Model classes:", model.names)

    writer = cv2.VideoWriter(
        cfg.OUTPUT_PATH, cv2.VideoWriter_fourcc(*"mp4v"), fps, (frame_w, frame_h)
    )
    if not writer.isOpened():
        raise SystemExit("Could not create the output video.")

    speed_est = SpeedEstimator()
    stats = ObjectStats()
    messages = MessageWriter()

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    frame_no = 0

    # ---------------------------------------------------------
    # Main loop
    # ---------------------------------------------------------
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
        cv2.imshow("Speed + distance estimation", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # ---------------------------------------------------------
    # Clean up + report
    # ---------------------------------------------------------
    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    messages.close()

    print_summary(speed_est, stats)


if __name__ == "__main__":
    main()
