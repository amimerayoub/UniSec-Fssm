"""
============================================================
  FSSM v3.0 — Utilities & Decision Logic
  ────────────────────────────────────────
  • Final identity decision (face + ReID fusion)
  • Bounding-box helpers
  • Intruder snapshot saving
  • Config loading
============================================================
"""

import os
import json
import logging
from datetime import datetime
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger("unisec.utils")

BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
INTRUDERS_DIR = os.path.join(BASE_DIR, "intruders")
CONFIG_FILE   = os.path.join(BASE_DIR, "config.py")


# ─────────────────────────────────────────────
#  Decision: fuse face + ReID results
# ─────────────────────────────────────────────
def decide_identity(
    face_result: Optional[dict],
    reid_result: Optional[dict],
    face_threshold: float = 0.60,
    reid_threshold:  float = 0.70,
) -> dict:
    """
    Fuse face recognition and ReID results into a single decision.

    Returns:
      { uid, name, confidence, method, agreed }
    """
    face_uid  = face_result.get("uid")  if face_result else None
    reid_uid  = reid_result.get("uid")  if reid_result else None
    face_conf = face_result.get("confidence", 0.0) if face_result else 0.0
    reid_conf = reid_result.get("confidence", 0.0) if reid_result else 0.0

    face_ok = face_uid is not None and face_conf >= face_threshold
    reid_ok = reid_uid is not None and reid_conf >= reid_threshold

    # Case 1 — Both agree
    if face_ok and reid_ok and face_uid == reid_uid:
        fused_conf = face_conf * 0.65 + reid_conf * 0.35
        return {
            "uid":        face_uid,
            "name":       face_result["name"],
            "confidence": round(fused_conf, 3),
            "method":     "face+reid",
            "agreed":     True,
        }

    # Case 2 — Conflict
    if face_ok and reid_ok and face_uid != reid_uid:
        logger.warning("Identity conflict: face=%s reid=%s", face_uid, reid_uid)
        return {"uid": None, "name": "Conflict", "confidence": 0.0,
                "method": "conflict", "agreed": False}

    # Case 3 — Face only
    if face_ok:
        return {
            "uid":        face_uid,
            "name":       face_result["name"],
            "confidence": round(face_conf, 3),
            "method":     "face",
            "agreed":     False,
        }

    # Case 4 — ReID only (stricter threshold already applied)
    if reid_ok:
        return {
            "uid":        reid_uid,
            "name":       reid_result["name"],
            "confidence": round(reid_conf, 3),
            "method":     "reid",
            "agreed":     False,
        }

    # Case 5 — Unknown
    return {"uid": None, "name": "Unknown", "confidence": 0.0,
            "method": "none", "agreed": False}


# ─────────────────────────────────────────────
#  Bounding-box helpers
# ─────────────────────────────────────────────
def xyxy_to_xywh(x1, y1, x2, y2) -> tuple:
    return x1, y1, x2 - x1, y2 - y1


def crop_from_box(frame: np.ndarray, x1, y1, x2, y2,
                  padding: int = 0) -> np.ndarray:
    """Safely crop a region from a frame with optional padding."""
    h, w = frame.shape[:2]
    x1 = max(0, x1 - padding)
    y1 = max(0, y1 - padding)
    x2 = min(w, x2 + padding)
    y2 = min(h, y2 + padding)
    return frame[y1:y2, x1:x2]


# ─────────────────────────────────────────────
#  Intruder snapshot
# ─────────────────────────────────────────────
def save_intruder(frame: np.ndarray, uid: str = "unknown") -> str:
    """Save a full frame snapshot to intruders/YYYY-MM-DD/."""
    today = datetime.now().strftime("%Y-%m-%d")
    day_dir = os.path.join(INTRUDERS_DIR, today)
    os.makedirs(day_dir, exist_ok=True)
    ts   = datetime.now().strftime("%H%M%S_%f")[:12]
    name = f"intruder_{uid}_{ts}.jpg"
    path = os.path.join(day_dir, name)
    cv2.imwrite(path, frame)
    return path


def purge_old_intruders(keep_days: int = 3):
    """Delete intruder folders older than keep_days."""
    if not os.path.isdir(INTRUDERS_DIR):
        return
    cutoff = datetime.now().toordinal() - keep_days
    for d in os.listdir(INTRUDERS_DIR):
        try:
            day_ord = datetime.strptime(d, "%Y-%m-%d").toordinal()
            if day_ord < cutoff:
                import shutil
                shutil.rmtree(os.path.join(INTRUDERS_DIR, d))
                logger.info("Purged intruder folder: %s", d)
        except ValueError:
            pass


# ─────────────────────────────────────────────
#  Drawing helpers
# ─────────────────────────────────────────────
COLOR_IDENTIFIED = (0, 230, 120)   # green
COLOR_UNKNOWN    = (40,  40, 255)  # red
COLOR_CONFLICT   = (0, 165, 255)   # orange

def draw_person(
    frame:      np.ndarray,
    x1: int, y1: int, x2: int, y2: int,
    name:       str,
    uid:        Optional[str],
    confidence: float,
    method:     str = "face",
    track_id:   Optional[int] = None,
    show_conf:  bool = True,
) -> None:
    """Draw bounding box + label on frame in-place."""
    identified = uid is not None and name not in ("Unknown", "Conflict")
    color = COLOR_IDENTIFIED if identified else COLOR_UNKNOWN
    if method == "conflict":
        color = COLOR_CONFLICT

    thickness = 2 + int(confidence * 2)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

    # Label text
    conf_str = f" {confidence:.0%}" if show_conf and confidence > 0 else ""
    method_tag = f"[{method.upper()}]" if method != "none" else ""
    label = f"{name}{conf_str} {method_tag}".strip()
    
    if name == "Unknown" and method == "none":
        label = f"Unidentified Person (T{track_id})" if track_id is not None else "Unidentified Person"

    if uid:
        label = f"{uid} — {label}"

    # Background rectangle for text
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    bg_y1 = max(0, y1 - th - 10)
    cv2.rectangle(frame, (x1, bg_y1), (x1 + tw + 8, y1), color, -1)
    cv2.putText(frame, label, (x1 + 4, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)

    # Track ID chip
    if track_id is not None:
        tid_label = f"T{track_id}"
        cv2.putText(frame, tid_label, (x1 + 4, y1 + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)


def draw_hud(frame: np.ndarray, camera_id: int = 0,
             person_count: int = 0, fps: float = 0.0) -> None:
    """Overlay HUD: timestamp, camera id, person count, FPS."""
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 44), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    ts    = datetime.now().strftime("%H:%M:%S")
    live_status = "🔴 LIVE" if fps > 10 else ("🟠 LOW FPS" if fps > 0 else "⚫ OFFLINE")
    title = f"{live_status} | CAM {camera_id} | {person_count} person(s) | {fps:.1f} FPS | {ts}"
    cv2.putText(frame, title, (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 1, cv2.LINE_AA)
