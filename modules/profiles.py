"""
Remember the limits of every video.
A video is recognised by its CONTENT (not its name), so a video that was set up
once never asks for its limits again - even if the file is renamed.
"""
import datetime
import hashlib
import json
from pathlib import Path


def fingerprint(data: bytes) -> str:
    """Short id of a video: size + first 4 MB + last 4 MB."""
    h = hashlib.sha256()
    h.update(str(len(data)).encode())
    h.update(data[:4_000_000])
    h.update(data[-4_000_000:])
    return h.hexdigest()[:16]


def _path(folder, vid):
    return Path(folder) / f"{vid}.json"


def load_profile(folder, vid):
    p = _path(folder, vid)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def save_profile(folder, vid, profile):
    Path(folder).mkdir(parents=True, exist_ok=True)
    profile = dict(profile)
    profile["saved_at"] = datetime.datetime.now().isoformat(timespec="seconds")
    _path(folder, vid).write_text(
        json.dumps(profile, indent=2, ensure_ascii=False), encoding="utf-8")


def delete_profile(folder, vid):
    p = _path(folder, vid)
    if p.exists():
        p.unlink()


def list_profiles(folder):
    """[(video_id, profile), ...] newest first."""
    out = []
    for p in Path(folder).glob("*.json"):
        prof = load_profile(folder, p.stem)
        if prof:
            out.append((p.stem, prof))
    out.sort(key=lambda x: x[1].get("saved_at", ""), reverse=True)
    return out


def profile_is_valid(profile):
    """4 corners + positive sizes."""
    try:
        return (len(profile["zone_points"]) == 4
                and profile["road_width_m"] > 0 and profile["road_length_m"] > 0)
    except (KeyError, TypeError):
        return False
