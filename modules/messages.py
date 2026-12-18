"""Live JSON message (one per frame, with timestamp)."""
import datetime
import json

import config as cfg
from modules.ttc import risk_of
from modules.utils import rnd


def make_object(tid, class_name, inside, speed, direction, dist, side, lateral, ttc):
    """Current data of one object, as it goes into the JSON message."""
    has_speed = speed is not None and inside
    return {
        "id": int(tid),
        "class": class_name,
        "in_zone": bool(inside),
        "speed_mps": rnd(speed) if has_speed else None,
        "direction": direction if has_speed else None,   # toward / away
        "distance_m": rnd(dist),                         # ground distance
        "position": side,                                # LEFT / CENTER / RIGHT
        "lateral_offset_m": rnd(lateral),                # - left, + right
        "ttc_s": rnd(ttc),                               # only CENTER + approaching
        "risk": risk_of(ttc),                            # HIGH / MEDIUM / LOW
    }



class MessageWriter:
    def __init__(self, message_file=None, echo=True):
        self.echo = echo

        # None = use config default
        # "" = disable file saving
        path = cfg.MESSAGE_FILE if message_file is None else message_file

        self.file = (
            open(path, "w", encoding="utf-8")
            if path else None
        )

    def send(self, frame_no, t, objects):
        """Print and save messages according to project settings."""

        if not (
            cfg.MESSAGE_EVERY_N_FRAMES
            and frame_no % cfg.MESSAGE_EVERY_N_FRAMES == 0
            and (objects or cfg.SEND_EMPTY_MESSAGES)
        ):
            return

        message = {
            "timestamp": datetime.datetime.now().isoformat(
                timespec="milliseconds"
            ),
            "video_time_s": round(t, 3),
            "frame": frame_no,
            "objects": objects,
        }

        line = json.dumps(message, ensure_ascii=False)

        if self.echo:
            print(line)

        if self.file:
            self.file.write(line + "\n")
            self.file.flush()

    def close(self):
        if self.file:
            self.file.close()
            self.file = None
