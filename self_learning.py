"""Self-Learning Module — background face capture & incremental retrain."""

import os
import time
import logging
import threading
from datetime import datetime
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger("unisec.self_learning")

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.join(BASE_DIR, "assets")

# ── Config ────────────────────────────────────────────────
LOW_TRIGGER          = 0.45   # confidence below this → might be wrong, skip
HIGH_TRIGGER         = 0.75   # confidence above this → no new capture needed
RETRAIN_COOLDOWN_S   = 300    # 5 min between self-learning events per UID
MAX_NEW_FRAMES       = 8      # max frames to capture per self-learning event
FRAME_CAPTURE_DELAY  = 0.4    # seconds between frame captures
MIN_QUALITY_SCORE    = 0.55   # minimum face quality to accept new frame

# ── Per-UID cooldown tracker ──────────────────────────────
_last_retrain_time: dict[str, float] = {}
_retrain_lock = threading.Lock()

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


# ─────────────────────────────────────────────
#  Should we trigger self-learning?
# ─────────────────────────────────────────────
def should_trigger(
    uid: str,
    confidence: float,
    method: str,
    enabled: bool = True,
) -> bool:
    """
    Decide whether to trigger a self-learning capture event.

    Args:
        uid:        Student UID (must be a known, confirmed identity)
        confidence: Recognition confidence (0.0–1.0)
        method:     Recognition method used ("face", "reid", "face+reid")
        enabled:    System-level self-learning toggle

    Returns True if we should capture new frames for this UID.
    """
    if not enabled or not uid:
        return False

    # Skip if confidence is too low (might be wrong match) or already high
    if confidence < LOW_TRIGGER or confidence >= HIGH_TRIGGER:
        return False

    # Prefer triggering when recognition was ReID-only (face not clearly seen)
    # But also allow after a low-confidence face match
    if method not in ("reid", "face", "face+reid"):
        return False

    # Check cooldown
    with _retrain_lock:
        last = _last_retrain_time.get(uid, 0.0)
        if time.monotonic() - last < RETRAIN_COOLDOWN_S:
            return False

    return True


# ─────────────────────────────────────────────
#  Capture new frames (background)
# ─────────────────────────────────────────────
def capture_and_retrain(
    uid: str,
    get_current_frame_fn,   # callable → np.ndarray (BGR) from camera thread
    confidence_before: float = 0.0,
    max_frames: int = MAX_NEW_FRAMES,
    quality_threshold: float = MIN_QUALITY_SCORE,
):
    """
    Run in a daemon thread. Captures new face frames for a UID
    and incrementally retrains the face module.

    Args:
        uid:                 Student UID to improve
        get_current_frame_fn: Callable that returns the current BGR frame
                              from the live camera thread (thread-safe)
        confidence_before:   Confidence that triggered this event (for logging)
        max_frames:          Max new images to capture
        quality_threshold:   Min face quality score to accept a frame
    """
    import face_module
    import database as db

    with _retrain_lock:
        _last_retrain_time[uid] = time.monotonic()

    student = db.find_student_by_uid(uid)
    if not student:
        logger.warning("Self-learning: uid=%s not found in DB.", uid)
        return

    uid_dir = os.path.join(ASSETS_DIR, str(uid))
    os.makedirs(uid_dir, exist_ok=True)

    logger.info(
        "Self-learning started: uid=%s name='%s' confidence_before=%.2f",
        uid, student["name"], confidence_before
    )

    saved_count = 0
    attempt     = 0
    max_attempts = max_frames * 3   # allow extra attempts for failures

    while saved_count < max_frames and attempt < max_attempts:
        attempt += 1
        time.sleep(FRAME_CAPTURE_DELAY)

        frame_bgr = get_current_frame_fn()
        if frame_bgr is None:
            continue

        # Detect and validate face quality
        result = face_module.detect_faces_for_capture(
            frame_bgr,
            scale=0.5,
            model="hog",
            min_face_height=80,
            blur_threshold=70.0,
        )

        if not result["face_found"]:
            logger.debug("Self-learning attempt %d: no face.", attempt)
            continue

        quality = result["quality"]
        if quality["score"] < quality_threshold:
            logger.debug(
                "Self-learning attempt %d: quality too low (%.2f < %.2f).",
                attempt, quality["score"], quality_threshold
            )
            continue

        # Save raw BGR frame (NOT enhanced — CLAHE corrupts training data)
        ts       = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:18]
        filename = f"sl_{ts}.jpg"
        filepath = os.path.join(uid_dir, filename)

        if cv2.imwrite(filepath, frame_bgr):
            saved_count += 1
            logger.debug("Self-learning saved: %s (quality=%.2f)", filepath, quality["score"])

    if saved_count == 0:
        logger.warning("Self-learning: no frames captured for uid=%s.", uid)
        return

    # ── Incremental retrain ───────────────────────────────
    logger.info("Self-learning: %d frames saved for uid=%s. Retraining…", saved_count, uid)

    old_count = int(student.get("capture_count", 0))
    old_quality = float(student.get("face_quality", 0.0))

    # Add new encodings without full rebuild
    new_quality = _incremental_encode(uid, student["name"], saved_count, old_quality)

    total_captures = _count_captures(uid)
    db.update_face_quality(uid, new_quality, total_captures)
    db.log_self_learning(
        uid=uid,
        trigger=f"low_confidence:{confidence_before:.2f}",
        images_added=saved_count,
        old_quality=old_quality,
        new_quality=new_quality,
    )

    logger.info(
        "Self-learning complete: uid=%s saved=%d quality %.2f→%.2f captures=%d",
        uid, saved_count, old_quality, new_quality, total_captures,
    )


def _incremental_encode(uid: str, name: str, new_frame_count: int,
                         old_quality: float) -> float:
    """
    Incrementally add new face encodings without full rebuild.
    Returns updated average quality score.
    """
    try:
        import face_module
        uid_dir = os.path.join(ASSETS_DIR, str(uid))
        if not os.path.isdir(uid_dir):
            return old_quality

        # Find newly added frames (sl_ prefix = self-learning)
        new_files = sorted(
            f for f in os.listdir(uid_dir)
            if f.startswith("sl_") and os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS
        )[-new_frame_count:]   # only the latest batch

        added = 0
        for fname in new_files:
            filepath = os.path.join(uid_dir, fname)
            if face_module.add_face(uid, name, filepath):
                added += 1

        if added == 0:
            return old_quality

        # Estimate new quality (heuristic: blend old + improvement factor)
        improvement = added / max(new_frame_count, 1) * 0.15
        new_quality = min(1.0, old_quality + improvement)
        return round(new_quality, 3)

    except Exception as e:
        logger.warning("Incremental encode failed for uid=%s: %s", uid, e)
        return old_quality


def _count_captures(uid: str) -> int:
    uid_dir = os.path.join(ASSETS_DIR, str(uid))
    if not os.path.isdir(uid_dir):
        return 0
    return sum(
        1 for f in os.listdir(uid_dir)
        if os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS
    )


# ─────────────────────────────────────────────
#  Public trigger (call from camera worker)
# ─────────────────────────────────────────────
def trigger_self_learning(
    uid: str,
    confidence: float,
    method: str,
    get_current_frame_fn,
    enabled: bool = True,
) -> bool:
    """
    Fire-and-forget: launch self-learning in a background thread if triggered.

    Returns True if self-learning was launched.
    """
    if not should_trigger(uid, confidence, method, enabled):
        return False

    t = threading.Thread(
        target=capture_and_retrain,
        args=(uid, get_current_frame_fn, confidence),
        daemon=True,
        name=f"sl-{uid}",
    )
    t.start()
    logger.info("Self-learning thread started for uid=%s (confidence=%.2f method=%s)",
                uid, confidence, method)
    return True


# ─────────────────────────────────────────────
#  Admin: manual trigger for a specific UID
# ─────────────────────────────────────────────
def force_retrain_uid(uid: str, get_current_frame_fn,
                       frames: int = 10) -> dict:
    """
    Admin action: force a self-learning retrain for a specific UID.
    Ignores cooldown.

    Returns status dict.
    """
    import database as db
    student = db.find_student_by_uid(uid)
    if not student:
        return {"success": False, "message": f"Student UID '{uid}' not found."}

    # Reset cooldown so it runs immediately
    with _retrain_lock:
        _last_retrain_time[uid] = 0.0

    trigger_self_learning(
        uid=uid,
        confidence=0.5,   # force trigger
        method="reid",
        get_current_frame_fn=get_current_frame_fn,
        enabled=True,
    )

    return {
        "success": True,
        "message": f"Self-learning started for {student['name']} ({uid}). "
                   f"Capturing up to {MAX_NEW_FRAMES} frames.",
    }
