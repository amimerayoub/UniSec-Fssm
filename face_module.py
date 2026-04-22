"""
============================================================
  FSSM v3.0 — Face Recognition Module
  ────────────────────────────────────
  Handles:
   • Loading reference images from assets/
   • Computing 128-dim face encodings via dlib
   • Real-time comparison with configurable threshold
   • Encoding cache (.pkl) with MD5 invalidation
============================================================
"""

import os
import pickle
import hashlib
import logging
from typing import Optional

import numpy as np

logger = logging.getLogger("unisec.face")

# ── Optional imports (graceful degradation) ───────────────
try:
    import face_recognition
    FACE_RECOGNITION_AVAILABLE = True
except ImportError:
    FACE_RECOGNITION_AVAILABLE = False
    logger.warning("face_recognition not installed — face module disabled.")

try:
    import database as db
    DB_AVAILABLE = True
except ImportError:
    DB_AVAILABLE = False

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
CACHE_FILE = os.path.join(BASE_DIR, "encodings_cache.pkl")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

# ── In-memory storage ─────────────────────────────────────
_encodings: list = []
_uids:      list = []
_names:     list = []
_loaded:    bool = False


# ─────────────────────────────────────────────
#  Cache helpers
# ─────────────────────────────────────────────
def _compute_assets_hash() -> str:
    """MD5 hash over all image filenames + sizes in assets/."""
    h = hashlib.md5()
    for root, _, files in os.walk(ASSETS_DIR):
        for fname in sorted(files):
            if os.path.splitext(fname)[1].lower() in IMAGE_EXTENSIONS:
                path = os.path.join(root, fname)
                h.update(fname.encode())
                h.update(str(os.path.getsize(path)).encode())
    return h.hexdigest()


def _load_cache() -> bool:
    """Try to load encodings from cache. Returns True if valid cache found."""
    if not os.path.exists(CACHE_FILE):
        return False
    try:
        with open(CACHE_FILE, "rb") as f:
            data = pickle.load(f)
        if data.get("hash") != _compute_assets_hash():
            logger.info("Assets changed — cache invalidated.")
            return False
        global _encodings, _uids, _names
        _encodings = data["encodings"]
        _uids      = data["uids"]
        _names     = data["names"]
        logger.info("Loaded %d face encodings from cache.", len(_encodings))
        return True
    except Exception as e:
        logger.warning("Cache load failed: %s", e)
        return False


def _save_cache():
    """Persist current encodings to disk cache."""
    try:
        with open(CACHE_FILE, "wb") as f:
            pickle.dump({
                "hash":      _compute_assets_hash(),
                "encodings": _encodings,
                "uids":      _uids,
                "names":     _names,
            }, f)
        logger.info("Face encoding cache saved (%d entries).", len(_encodings))
    except Exception as e:
        logger.warning("Cache save failed: %s", e)


# ─────────────────────────────────────────────
#  Module initialization
# ─────────────────────────────────────────────
def load_known_faces(force_reload: bool = False) -> int:
    """
    Load all known face encodings from assets/.
    Each sub-folder name = UID.
    Returns number of encodings loaded.
    """
    global _encodings, _uids, _names, _loaded

    if not FACE_RECOGNITION_AVAILABLE:
        return 0

    if not force_reload and _load_cache():
        _loaded = True
        return len(_encodings)

    logger.info("Building face encodings from assets/ ...")
    _encodings, _uids, _names = [], [], []

    if not os.path.isdir(ASSETS_DIR):
        logger.warning("assets/ folder not found.")
        _loaded = True
        return 0

    for uid_folder in sorted(os.listdir(ASSETS_DIR)):
        folder_path = os.path.join(ASSETS_DIR, uid_folder)
        if not os.path.isdir(folder_path):
            continue
        uid = uid_folder

        # Resolve name from DB or fallback to UID
        name = uid
        if DB_AVAILABLE:
            student = db.find_student_by_uid(uid)
            if student:
                name = student["name"]

        loaded_for_uid = 0
        for fname in sorted(os.listdir(folder_path)):
            if os.path.splitext(fname)[1].lower() not in IMAGE_EXTENSIONS:
                continue
            img_path = os.path.join(folder_path, fname)
            try:
                img = face_recognition.load_image_file(img_path)
                encodings = face_recognition.face_encodings(img)
                if not encodings:
                    logger.debug("No face in %s — skipped.", fname)
                    continue
                _encodings.append(encodings[0])
                _uids.append(uid)
                _names.append(name)
                loaded_for_uid += 1
            except Exception as e:
                logger.warning("Error encoding %s: %s", img_path, e)

        if loaded_for_uid:
            logger.debug("UID %s (%s): %d encoding(s).", uid, name, loaded_for_uid)

    _save_cache()
    _loaded = True
    logger.info("Face module ready: %d encodings for %d UIDs.",
                len(_encodings), len(set(_uids)))
    return len(_encodings)


# ─────────────────────────────────────────────
#  Real-time recognition
# ─────────────────────────────────────────────
def recognize_faces(
    frame_rgb: np.ndarray,
    tolerance: float = 0.55,
    model: str = "hog",          # "hog" (fast/CPU) or "cnn" (precise/GPU)
    scale: float = 0.25,
) -> list[dict]:
    """
    Detect and identify faces in an RGB frame.

    Returns list of dicts:
      { uid, name, confidence, top, right, bottom, left }
    """
    if not FACE_RECOGNITION_AVAILABLE or not _loaded or not _encodings:
        return []

    # ── Downscale for faster detection ───────────────────
    import cv2
    small = cv2.resize(frame_rgb, (0, 0), fx=scale, fy=scale)

    locations  = face_recognition.face_locations(small, model=model)
    encodings  = face_recognition.face_encodings(small, locations)

    results = []
    inv = 1.0 / scale

    for enc, loc in zip(encodings, locations):
        # Scale bounding box back to original size
        top, right, bottom, left = [int(v * inv) for v in loc]

        # Compare against known encodings
        distances = face_recognition.face_distance(_encodings, enc)
        if not len(distances):
            continue

        best_idx  = int(np.argmin(distances))
        best_dist = float(distances[best_idx])

        if best_dist > tolerance:
            results.append({
                "uid": None, "name": "Unknown",
                "confidence": 0.0,
                "top": top, "right": right, "bottom": bottom, "left": left,
            })
            continue

        # Confidence: 1 - normalized distance
        confidence = float(np.clip(1.0 - best_dist / tolerance, 0.0, 1.0))

        results.append({
            "uid":        _uids[best_idx],
            "name":       _names[best_idx],
            "confidence": round(confidence, 3),
            "top":        top,
            "right":      right,
            "bottom":     bottom,
            "left":       left,
        })

    return results


def add_face(uid: str, name: str, image_path: str) -> bool:
    """
    Add a single new face encoding to the in-memory store.
    Call after registering a new student to avoid full reload.
    """
    if not FACE_RECOGNITION_AVAILABLE:
        return False
    try:
        img = face_recognition.load_image_file(image_path)
        encs = face_recognition.face_encodings(img)
        if not encs:
            return False
        _encodings.append(encs[0])
        _uids.append(uid)
        _names.append(name)
        _save_cache()
        return True
    except Exception as e:
        logger.warning("add_face error: %s", e)
        return False


def is_available() -> bool:
    return FACE_RECOGNITION_AVAILABLE and _loaded
