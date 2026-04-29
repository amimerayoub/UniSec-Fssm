"""
============================================================
  FSSM v4.1 — Fixed /api/v1/members/capture Route
  ─────────────────────────────────────────────────
  Drop-in replacement for the capture endpoint in app.py.

  Bug fixes:
   • BGR → RGB conversion before face_recognition
   • CLAHE preprocessing for low-light robustness
   • Accept len(faces) > 0 (not == 1)
   • Use largest face when multiple detected
   • Face size validation (min 80px)
   • Laplacian blur check
   • 5-frame stability counter per UID
   • Quality score returned to frontend
   • Specific error messages for each failure mode
   • Debug mode: annotated frame saved for inspection

  This file shows the fixed route function.
  Paste it into app.py replacing the old /api/v1/members/capture.
============================================================
"""

import os
import base64
import logging
from datetime import datetime

import cv2
import numpy as np
from flask import request, jsonify

import config as cfg
import face_module

logger = logging.getLogger("unisec.capture")

BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR    = os.path.join(BASE_DIR, "assets")
STATIC_DIR    = os.path.join(BASE_DIR, "static")
DEBUG_CAPTURE = os.environ.get("DEBUG_CAPTURE", "false").lower() == "true"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


# ─────────────────────────────────────────────────────────
#  Helper — decode base64 frame from browser
# ─────────────────────────────────────────────────────────
def _decode_base64_frame(b64: str) -> np.ndarray | None:
    """Decode a base64 JPEG string into a BGR numpy array."""
    if not b64:
        return None
    if "," in b64:
        b64 = b64.split(",", 1)[1]
    try:
        img_bytes = base64.b64decode(b64)
        img_arr   = np.frombuffer(img_bytes, np.uint8)
        frame_bgr = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
        return frame_bgr
    except Exception as e:
        logger.warning("Base64 decode failed: %s", e)
        return None


# ─────────────────────────────────────────────────────────
#  Route handler — paste into app.py
# ─────────────────────────────────────────────────────────
def capture_member_fixed():
    """
    POST /api/v1/members/capture

    Body JSON:
        uid   : str   — student UID
        image : str   — base64 JPEG frame from browser camera

    Returns JSON:
        status        : "saved" | "no_face" | "low_quality" | "error"
        message       : human-readable description
        face_detected : bool
        quality       : {ok, reason, height, sharpness, score}
        total_captures: int
        luminance     : float
        stable        : bool
        stable_count  : int
    """
    body  = request.get_json(force=True) or {}
    uid   = str(body.get("uid", "")).strip()
    b64   = body.get("image", "")

    if not uid or not b64:
        return jsonify({
            "status": "error",
            "message": "uid and image are required.",
            "face_detected": False,
        }), 400

    # ── Decode frame ──────────────────────────────────────
    frame_bgr = _decode_base64_frame(b64)
    if frame_bgr is None:
        return jsonify({
            "status": "error",
            "message": "Could not decode image. Invalid base64 or corrupt JPEG.",
            "face_detected": False,
        }), 400

    # ── Run fixed face detection ──────────────────────────
    result = face_module.detect_faces_for_capture(
        frame_bgr,
        scale=cfg.CAPTURE_FACE_SCALE,
        model="hog",
        min_face_height=80,
        blur_threshold=80.0,
    )

    lum   = result["luminance"]
    qual  = result["quality"]
    found = result["face_found"]

    # ── Update stability counter ──────────────────────────
    stable = face_module.update_stability(
        key=f"cap_{uid}",
        face_found=found,
        required_hits=cfg.CAPTURE_STABILITY_HITS,
        window_size=cfg.CAPTURE_STABILITY_WINDOW,
        reset_after_misses=cfg.CAPTURE_STABILITY_RESET_MISSES,
    )
    stable_state = face_module.get_stability_progress(f"cap_{uid}")
    stable_count = stable_state["hits"]

    # ── Debug: save annotated frame ───────────────────────
    if DEBUG_CAPTURE:
        debug_frame = face_module.draw_debug(frame_bgr, result, stability_key=f"cap_{uid}")
        debug_dir   = os.path.join(STATIC_DIR, "debug_captures")
        os.makedirs(debug_dir, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:18]
        cv2.imwrite(os.path.join(debug_dir, f"debug_{uid}_{ts}.jpg"), debug_frame)

    # ── No face detected ──────────────────────────────────
    if not found:
        return jsonify({
            "status":         "no_face",
            "message":        result["message"],
            "face_detected":  False,
            "quality":        qual,
            "luminance":      lum,
            "stable":         False,
            "stable_count":   stable_count,
            "stability_window": stable_state["window_size"],
            "total_captures": _count_captures(uid),
        })

    # ── Face found but not yet stable ────────────────────
    if not stable:
        return jsonify({
            "status":         "stabilizing",
            "message":        f"Hold still... ({stable_count}/{stable_state['window_size']} stable frames)",
            "face_detected":  True,
            "quality":        qual,
            "luminance":      lum,
            "stable":         False,
            "stable_count":   stable_count,
            "stability_window": stable_state["window_size"],
            "total_captures": _count_captures(uid),
        })

    # ── Face is stable — check quality ────────────────────
    if not qual["ok"]:
        return jsonify({
            "status":         "low_quality",
            "message":        qual["reason"],
            "face_detected":  True,
            "quality":        qual,
            "luminance":      lum,
            "stable":         True,
            "stable_count":   stable_count,
            "stability_window": stable_state["window_size"],
            "total_captures": _count_captures(uid),
        })

    # ── SAVE the frame ────────────────────────────────────
    uid_dir = os.path.join(ASSETS_DIR, uid)
    os.makedirs(uid_dir, exist_ok=True)

    ts       = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:18]
    filename = f"capture_{ts}.jpg"
    filepath = os.path.join(uid_dir, filename)

    # FIX: Save at maximum quality with proper color
    success = cv2.imwrite(filepath, frame_bgr, [
        cv2.IMWRITE_JPEG_QUALITY, 95,
        cv2.IMWRITE_JPEG_OPTIMIZE, 1,
    ])

    if not success:
        return jsonify({
            "status":  "error",
            "message": f"Failed to save image to {filepath}",
            "face_detected": True,
        }), 500

    # Reset stability counter after successful save
    face_module.reset_stability(f"cap_{uid}")

    total = _count_captures(uid)
    logger.info(
        "Capture saved: uid=%s file=%s quality=%.2f stable=%d/%d total=%d",
        uid,
        filename,
        qual["score"],
        stable_count,
        stable_state["window_size"],
        total,
    )

    return jsonify({
        "status":         "saved",
        "message":        f"Frame {total} saved - {qual['reason']}",
        "face_detected":  True,
        "filename":       filename,
        "quality":        qual,
        "luminance":      lum,
        "stable":         True,
        "stable_count":   stable_count,
        "stability_window": stable_state["window_size"],
        "total_captures": total,
    })


def _count_captures(uid: str) -> int:
    """Count saved images for a UID."""
    uid_dir = os.path.join(ASSETS_DIR, str(uid))
    if not os.path.isdir(uid_dir):
        return 0
    return sum(
        1 for f in os.listdir(uid_dir)
        if os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS
    )


# ─────────────────────────────────────────────────────────
#  Server-side capture (uses live webcam frame directly)
#  Better alternative: avoids browser→server frame mismatch
# ─────────────────────────────────────────────────────────
def capture_from_live_frame(uid: str, live_frame_bgr: np.ndarray) -> dict:
    """
    Capture directly from the server-side webcam frame.
    Call this from the camera worker thread when capture is requested.
    Eliminates the browser→server frame synchronization problem entirely.

    Args:
        uid:             Student UID
        live_frame_bgr:  Current BGR frame from the camera worker thread

    Returns same dict as the /capture route response.
    """
    if live_frame_bgr is None:
        return {"status": "error", "message": "No live frame available."}

    result = face_module.detect_faces_for_capture(
        live_frame_bgr,
        scale=cfg.CAPTURE_FACE_SCALE,
        model="hog",
        min_face_height=80,
        blur_threshold=80.0,
    )

    found = result["face_found"]
    qual  = result["quality"]
    lum   = result["luminance"]

    stable = face_module.update_stability(
        key=f"srv_{uid}",
        face_found=found,
        required_hits=cfg.CAPTURE_STABILITY_HITS,
        window_size=cfg.CAPTURE_STABILITY_WINDOW,
        reset_after_misses=cfg.CAPTURE_STABILITY_RESET_MISSES,
    )
    stable_state = face_module.get_stability_progress(f"srv_{uid}")

    if not found or not stable or not qual["ok"]:
        return {
            "status":  "no_face" if not found else ("stabilizing" if not stable else "low_quality"),
            "message": result["message"],
            "face_detected": found,
            "quality": qual,
            "luminance": lum,
            "stable": stable,
            "stable_count": stable_state["hits"],
            "stability_window": stable_state["window_size"],
        }

    uid_dir  = os.path.join(ASSETS_DIR, str(uid))
    os.makedirs(uid_dir, exist_ok=True)
    ts       = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:18]
    filename = f"srv_{ts}.jpg"
    cv2.imwrite(os.path.join(uid_dir, filename), live_frame_bgr, [  # FIX: max quality
        cv2.IMWRITE_JPEG_QUALITY, 95,
        cv2.IMWRITE_JPEG_OPTIMIZE, 1,
    ])
    face_module.reset_stability(f"srv_{uid}")

    logger.info(
        "Server capture saved: uid=%s file=%s quality=%.2f stable=%d/%d total=%d",
        uid,
        filename,
        qual["score"],
        stable_state["hits"],
        stable_state["window_size"],
        _count_captures(uid),
    )

    return {
        "status":         "saved",
        "message":        f"Server capture saved: {filename}",
        "face_detected":  True,
        "filename":       filename,
        "quality":        qual,
        "luminance":      lum,
        "stable":         True,
        "stable_count":   stable_state["hits"],
        "stability_window": stable_state["window_size"],
        "total_captures": _count_captures(uid),
    }
