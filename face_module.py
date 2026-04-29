"""Face detection & recognition module — cascading DNN/Haar/HOG pipeline."""

import os
import pickle
import hashlib
import logging
import time
from collections import deque
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger("unisec.face")

# ── Optional imports ──────────────────────────────────────
try:
    import face_recognition
    FACE_RECOGNITION_AVAILABLE = True
except ImportError:
    FACE_RECOGNITION_AVAILABLE = False
    logger.warning("face_recognition not installed — face module will use OpenCV fallback.")

try:
    import database as db
    DB_AVAILABLE = True
except ImportError:
    DB_AVAILABLE = False

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
CACHE_FILE = os.path.join(BASE_DIR, "encodings.pkl")
MODELS_DIR = os.path.join(BASE_DIR, "models")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

# ── Module state ──────────────────────────────────────────
_encodings: list = []
_uids:      list = []
_names:     list = []
_loaded:    bool = False

STABILITY_WINDOW = 10
STABILITY_MIN_HITS = 6
STABILITY_RESET_MISSES = 8

_stability_counters: dict = {}


# ─────────────────────────────────────────────
#  CASCADING FACE DETECTOR (OpenCV-based)
#  Works WITHOUT face_recognition library!
# ─────────────────────────────────────────────

# --- Layer 1: OpenCV DNN SSD face detector (best accuracy) ---
_dnn_net = None
_DNN_AVAILABLE = False
_dnn_proto = os.path.join(MODELS_DIR, "deploy.prototxt")
_dnn_model = os.path.join(MODELS_DIR, "res10_300x300_ssd_iter_140000.caffemodel")

if os.path.exists(_dnn_proto) and os.path.exists(_dnn_model):
    try:
        _dnn_net = cv2.dnn.readNetFromCaffe(_dnn_proto, _dnn_model)
        _DNN_AVAILABLE = True
        logger.info("OpenCV DNN face detector loaded (SSD ResNet-10).")
    except Exception as e:
        logger.warning("Failed to load DNN face detector: %s", e)
else:
    logger.info("DNN face model not found at %s — will use Haar cascade.", MODELS_DIR)

# --- Layer 2: Haar Cascade (fast fallback, always available) ---
_haar_frontal = None
_haar_profile = None
_HAAR_AVAILABLE = False

try:
    _haar_frontal = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml"
    )
    _haar_profile = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_profileface.xml"
    )
    _HAAR_AVAILABLE = not _haar_frontal.empty()
    if _HAAR_AVAILABLE:
        logger.info("Haar cascade face detector loaded (frontal + profile).")
except Exception as e:
    logger.warning("Haar cascade init failed: %s", e)


def detect_faces_opencv(
    frame_bgr: np.ndarray,
    min_confidence: float = 0.5,
    min_face_size: int = 40,
) -> list[dict]:
    """
    Detect faces using OpenCV (NO face_recognition needed).

    Cascading strategy:
      1. DNN SSD (best for low-light, angles, partial occlusion)
      2. Haar frontal + profile cascade (fast fallback)

    Returns list of dicts: {top, right, bottom, left, confidence, method}
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return []

    h, w = frame_bgr.shape[:2]
    results = []

    # ── Layer 1: DNN SSD ──────────────────────────────────
    if _DNN_AVAILABLE and _dnn_net is not None:
        try:
            blob = cv2.dnn.blobFromImage(
                frame_bgr, 1.0, (300, 300),
                (104.0, 177.0, 123.0), swapRB=False, crop=False
            )
            _dnn_net.setInput(blob)
            detections = _dnn_net.forward()

            for i in range(detections.shape[2]):
                confidence = float(detections[0, 0, i, 2])
                if confidence < min_confidence:
                    continue
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                x1, y1, x2, y2 = box.astype(int)
                # Clamp to frame
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(w, x2)
                y2 = min(h, y2)
                face_h = y2 - y1
                face_w = x2 - x1
                if face_h < min_face_size or face_w < min_face_size:
                    continue
                results.append({
                    "top": y1, "right": x2, "bottom": y2, "left": x1,
                    "confidence": confidence, "method": "dnn"
                })

            if results:
                return results
        except Exception as e:
            logger.debug("DNN detection error: %s", e)

    # ── Layer 2: Haar Cascade ─────────────────────────────
    if _HAAR_AVAILABLE:
        try:
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            gray = cv2.equalizeHist(gray)

            # Frontal faces
            faces_frontal = _haar_frontal.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(min_face_size, min_face_size),
                flags=cv2.CASCADE_SCALE_IMAGE,
            )
            for (x, y, fw, fh) in faces_frontal:
                results.append({
                    "top": y, "right": x + fw, "bottom": y + fh, "left": x,
                    "confidence": 0.75, "method": "haar_frontal"
                })

            # Profile faces (only if no frontal found)
            if not results and _haar_profile is not None:
                faces_profile = _haar_profile.detectMultiScale(
                    gray,
                    scaleFactor=1.1,
                    minNeighbors=4,
                    minSize=(min_face_size, min_face_size),
                    flags=cv2.CASCADE_SCALE_IMAGE,
                )
                for (x, y, fw, fh) in faces_profile:
                    results.append({
                        "top": y, "right": x + fw, "bottom": y + fh, "left": x,
                        "confidence": 0.65, "method": "haar_profile"
                    })

            if results:
                return results
        except Exception as e:
            logger.debug("Haar detection error: %s", e)

    return results


def detect_faces_any(
    frame_bgr: np.ndarray,
    min_confidence: float = 0.45,
    min_face_size: int = 40,
    use_preprocessing: bool = True,
) -> list[dict]:
    """
    Full cascading face detection: OpenCV DNN → Haar → face_recognition.
    Guaranteed to work even without face_recognition installed.
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return []

    # Preprocess for low-light
    if use_preprocessing:
        frame_bgr = preprocess_frame(frame_bgr)

    # Try OpenCV detectors first (always available)
    results = detect_faces_opencv(frame_bgr, min_confidence, min_face_size)
    if results:
        return results

    # Try face_recognition as final layer
    if FACE_RECOGNITION_AVAILABLE:
        try:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            small = cv2.resize(rgb, (0, 0), fx=0.5, fy=0.5)
            locations = face_recognition.face_locations(small, model="hog")
            for (top, right, bottom, left) in locations:
                results.append({
                    "top": top * 2, "right": right * 2,
                    "bottom": bottom * 2, "left": left * 2,
                    "confidence": 0.70, "method": "hog"
                })
        except Exception as e:
            logger.debug("face_recognition detection error: %s", e)

    return results


# ─────────────────────────────────────────────
#  PREPROCESSING — CLAHE contrast enhancement
# ─────────────────────────────────────────────
def preprocess_frame(frame_bgr: np.ndarray) -> np.ndarray:
    """
    Enhance a BGR frame for better face detection in low light.

    Steps:
    1. Light Gaussian blur to reduce sensor noise
    2. Convert to LAB color space
    3. Apply CLAHE on L (luminance) channel only
    4. Reconstruct BGR — colors preserved, contrast improved
    5. Optional brightness boost for very dark frames

    Returns enhanced BGR frame.
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return frame_bgr

    # Step 1: reduce noise before boosting contrast
    blurred = cv2.GaussianBlur(frame_bgr, (3, 3), 0)

    # Step 2 & 3: CLAHE on luminance channel only (preserves colors)
    lab = cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l)

    lab_enhanced = cv2.merge([l_enhanced, a, b])
    enhanced = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)

    # Step 5: auto-boost if frame is dark (mean luminance < 80)
    mean_lum = float(np.mean(l))
    if mean_lum < 80:
        alpha = 1.0 + (80 - mean_lum) / 80 * 0.6   # up to 1.6×
        beta  = int((80 - mean_lum) * 0.4)           # up to +32
        enhanced = cv2.convertScaleAbs(enhanced, alpha=alpha, beta=beta)
        logger.debug("Low-light boost applied: mean_lum=%.1f alpha=%.2f beta=%d",
                     mean_lum, alpha, beta)

    return enhanced


# ─────────────────────────────────────────────
#  QUALITY CHECKS
# ─────────────────────────────────────────────
def check_face_quality(
    frame_rgb: np.ndarray,
    top: int, right: int, bottom: int, left: int,
    min_height: int = 80,
    blur_threshold: float = 80.0,
) -> dict:
    """
    Validate a detected face region for capture quality.

    Returns:
        {
          "ok": bool,
          "reason": str,
          "height": int,
          "sharpness": float,
          "score": float  # 0.0 – 1.0
        }
    """
    face_h = bottom - top
    face_w = right - left

    # 1. Size check
    if face_h < min_height:
        return {
            "ok": False,
            "reason": f"Face too small ({face_h}px). Move closer (min {min_height}px).",
            "height": face_h, "sharpness": 0.0, "score": 0.0,
        }

    # 2. Centrality check
    h, w = frame_rgb.shape[:2]
    center_x = (left + right) / 2.0
    center_y = (top + bottom) / 2.0
    if not (w * 0.20 <= center_x <= w * 0.80 and h * 0.15 <= center_y <= h * 0.85):
        return {
            "ok": False,
            "reason": "Face not centered. Align your face inside the guide.",
            "height": face_h, "sharpness": 0.0, "score": 0.0,
        }
    t = max(0, top);    b = min(h, bottom)
    l = max(0, left);   r = min(w, right)
    face_crop = frame_rgb[t:b, l:r]

    if face_crop.size == 0:
        return {"ok": False, "reason": "Empty face crop.", "height": 0,
                "sharpness": 0.0, "score": 0.0}

    # 3. Blur / sharpness check (Laplacian variance)
    gray_crop  = cv2.cvtColor(face_crop, cv2.COLOR_RGB2GRAY)
    sharpness  = float(cv2.Laplacian(gray_crop, cv2.CV_64F).var())

    if sharpness < blur_threshold:
        return {
            "ok": False,
            "reason": f"Face is blurry (sharpness={sharpness:.1f}). Hold still.",
            "height": face_h, "sharpness": sharpness, "score": 0.0,
        }

    # 4. Compute composite quality score (0.0 – 1.0)
    size_score     = min(1.0, face_h / 200.0)          # ideal: 200px height
    sharpness_score = min(1.0, sharpness / 300.0)       # ideal: 300+ variance
    score = size_score * 0.5 + sharpness_score * 0.5

    return {
        "ok": True,
        "reason": "OK",
        "height": face_h,
        "sharpness": sharpness,
        "score": round(score, 3),
    }


def frame_luminance(frame_bgr: np.ndarray) -> float:
    """Return mean luminance (0–255) of a BGR frame."""
    if frame_bgr is None:
        return 0.0
    yuv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YUV)
    return float(np.mean(yuv[:, :, 0]))


# ─────────────────────────────────────────────
#  STABILITY COUNTER
# ─────────────────────────────────────────────
def update_stability(
    key: str,
    face_found: bool,
    required_hits: int = STABILITY_MIN_HITS,
    window_size: int = STABILITY_WINDOW,
    reset_after_misses: int = STABILITY_RESET_MISSES,
) -> bool:
    """
    Track stability using a sliding window instead of consecutive-only hits.
    """
    state = _stability_counters.get(key)
    if (
        not isinstance(state, dict)
        or state.get("window_size") != window_size
        or state.get("required_hits") != required_hits
        or state.get("reset_after_misses") != reset_after_misses
    ):
        state = {
            "history": deque(maxlen=window_size),
            "misses": 0,
            "window_size": window_size,
            "required_hits": required_hits,
            "reset_after_misses": reset_after_misses,
        }
        _stability_counters[key] = state

    history = state["history"]
    history.append(bool(face_found))

    if face_found:
        state["misses"] = 0
    else:
        state["misses"] += 1
        if state["misses"] >= reset_after_misses:
            history.clear()

    hits = sum(1 for item in history if item)
    return len(history) >= required_hits and hits >= required_hits


def reset_stability(key: str):
    _stability_counters.pop(key, None)


def get_stability_count(key: str) -> int:
    state = _stability_counters.get(key)
    if not isinstance(state, dict):
        return 0
    return sum(1 for item in state["history"] if item)


def get_stability_progress(key: str) -> dict:
    state = _stability_counters.get(key)
    if not isinstance(state, dict):
        return {
            "hits": 0,
            "window_size": STABILITY_WINDOW,
            "required_hits": STABILITY_MIN_HITS,
            "reset_after_misses": STABILITY_RESET_MISSES,
            "stable": False,
        }

    hits = sum(1 for item in state["history"] if item)
    return {
        "hits": hits,
        "window_size": state["window_size"],
        "required_hits": state["required_hits"],
        "reset_after_misses": state["reset_after_misses"],
        "stable": len(state["history"]) >= state["required_hits"] and hits >= state["required_hits"],
    }


# ─────────────────────────────────────────────
#  CACHE HELPERS
# ─────────────────────────────────────────────
def _compute_assets_hash() -> str:
    """MD5 hash of all asset filenames + sizes."""
    h = hashlib.md5()
    if not os.path.isdir(ASSETS_DIR):
        return h.hexdigest()
    for root, _, files in os.walk(ASSETS_DIR):
        for fname in sorted(files):
            if os.path.splitext(fname)[1].lower() in IMAGE_EXTENSIONS:
                path = os.path.join(root, fname)
                h.update(fname.encode())
                h.update(str(os.path.getsize(path)).encode())
                h.update(str(os.path.getmtime(path)).encode()) # FIX: include mtime
    return h.hexdigest()


def _load_cache() -> bool:
    if not os.path.exists(CACHE_FILE):
        return False
    try:
        with open(CACHE_FILE, "rb") as f:
            data = pickle.load(f)
        if not isinstance(data, dict) or "encodings" not in data:
            return False
        stored_hash = data.get("hash", "")
        if stored_hash and stored_hash != _compute_assets_hash():
            logger.info("Assets changed — face cache invalidated.")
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
    try:
        os.makedirs(os.path.dirname(CACHE_FILE) or ".", exist_ok=True)
        with open(CACHE_FILE, "wb") as f:
            pickle.dump({
                "hash":      _compute_assets_hash(),
                "encodings": _encodings,
                "uids":      _uids,
                "names":     _names,
            }, f)
        logger.info("Face cache saved (%d entries).", len(_encodings))
    except Exception as e:
        logger.warning("Cache save failed: %s", e)


# ─────────────────────────────────────────────
#  BUILD FROM ASSETS
# ─────────────────────────────────────────────
def _build_from_assets() -> int:
    """Encode all faces from assets/ folder."""
    global _encodings, _uids, _names
    _encodings, _uids, _names = [], [], []

    if not FACE_RECOGNITION_AVAILABLE:
        return 0

    if not os.path.isdir(ASSETS_DIR):
        logger.warning("assets/ folder not found.")
        return 0

    for uid_folder in sorted(os.listdir(ASSETS_DIR)):
        folder_path = os.path.join(ASSETS_DIR, uid_folder)
        if not os.path.isdir(folder_path):
            continue

        uid  = uid_folder
        name = uid
        if DB_AVAILABLE:
            student = db.find_student_by_uid(uid)
            if student:
                name = student["name"]

        for fname in sorted(os.listdir(folder_path)):
            if os.path.splitext(fname)[1].lower() not in IMAGE_EXTENSIONS:
                continue
            img_path = os.path.join(folder_path, fname)
            try:
                # ── FIX: face_recognition.load_image_file returns RGB ──
                img  = face_recognition.load_image_file(img_path)   # already RGB
                encs = face_recognition.face_encodings(img)
                if not encs:
                    logger.debug("No face in %s — skipped.", img_path)
                    continue
                _encodings.append(encs[0])
                _uids.append(uid)
                _names.append(name)
            except Exception as e:
                logger.warning("Error encoding %s: %s", img_path, e)

    logger.info("Built %d encodings from assets/.", len(_encodings))
    return len(_encodings)


# ─────────────────────────────────────────────
#  PUBLIC API — load
# ─────────────────────────────────────────────
def load_known_faces(force_reload: bool = False) -> int:
    """Load or rebuild face encodings."""
    global _loaded
    if not FACE_RECOGNITION_AVAILABLE:
        _loaded = True
        return 0
    if not force_reload and _load_cache():
        _loaded = True
        return len(_encodings)
    logger.info("Building face encodings from assets/…")
    n = _build_from_assets()
    if n > 0:
        _save_cache()
    _loaded = True
    return n


# ─────────────────────────────────────────────
#  PUBLIC API — recognize (real-time stream)
# ─────────────────────────────────────────────
def recognize_faces(
    frame_rgb: np.ndarray,
    tolerance: float = 0.62,
    model: str = "hog",
    scale: float = 0.75,
    preprocess: bool = True,
) -> list[dict]:
    """
    Recognize faces in an RGB frame (real-time use).

    Args:
        frame_rgb:   Frame in RGB format (already converted from BGR)
        tolerance:   Match distance threshold (lower = stricter)
        model:       "hog" (fast) or "cnn" (accurate, needs GPU)
        scale:       Resize factor before detection (0.25 = fast, 0.5 = accurate)
        preprocess:  Apply CLAHE enhancement before detection

    Returns list of dicts with uid, name, confidence, bbox coords.
    """
    if not FACE_RECOGNITION_AVAILABLE or not _loaded or not _encodings:
        return []

    logger.debug(
        "Face recognition attempt: input_shape=%s scale=%.2f preprocess=%s model=%s",
        getattr(frame_rgb, "shape", None),
        scale,
        preprocess,
        model,
    )

    if frame_rgb is not None and len(frame_rgb.shape) == 3:
        frame_bgr_work = frame_rgb.copy()

        if preprocess:
            frame_bgr_work = preprocess_frame(frame_bgr_work)

        frame_rgb = cv2.cvtColor(frame_bgr_work, cv2.COLOR_BGR2RGB)
    elif preprocess and frame_rgb is not None:
        frame_bgr_work = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        frame_bgr_work = preprocess_frame(frame_bgr_work)
        frame_rgb = cv2.cvtColor(frame_bgr_work, cv2.COLOR_BGR2RGB)

    # ── RESIZE for speed ──────────────────────────────────
    small = cv2.resize(frame_rgb, (0, 0), fx=scale, fy=scale)
    inv_scale = 1.0 / scale

    # ── DETECT ────────────────────────────────────────────
    locations = face_recognition.face_locations(small, model=model)
    if not locations:
        # FIX: Try with upsampling for small/far faces
        locations = face_recognition.face_locations(
            small, number_of_times_to_upsample=2, model=model
        )
    if not locations:
        logger.debug("Face recognition result: no faces detected at scale %.2f", scale)
        return []

    logger.debug(
        "Face recognition result: faces=%d largest_height=%d",
        len(locations),
        max((bottom - top) for top, _, bottom, _ in locations),
    )

    encodings = face_recognition.face_encodings(small, locations, num_jitters=1)  # FIX: added num_jitters
    results   = []

    for enc, loc in zip(encodings, locations):
        # Scale bounding box back to original size
        top, right, bottom, left = [int(v * inv_scale) for v in loc]

        distances = face_recognition.face_distance(_encodings, enc)
        if not len(distances):
            results.append({"uid": None, "name": "Unknown", "confidence": 0.0,
                             "top": top, "right": right, "bottom": bottom, "left": left})
            continue

        best_idx  = int(np.argmin(distances))
        best_dist = float(distances[best_idx])

        if best_dist > tolerance:
            results.append({"uid": None, "name": "Unknown", "confidence": 0.0,
                             "top": top, "right": right, "bottom": bottom, "left": left})
            continue

        confidence = float(np.clip(1.0 - best_dist / tolerance, 0.0, 1.0))
        results.append({
            "uid":        _uids[best_idx],
            "name":       _names[best_idx],
            "confidence": round(confidence, 3),
            "top": top, "right": right, "bottom": bottom, "left": left,
        })

    return results


# ─────────────────────────────────────────────
#  PUBLIC API — detect for capture (high quality)
# ─────────────────────────────────────────────
def detect_faces_for_capture(
    frame_bgr: np.ndarray,
    scale: float = 0.75,
    model: str = "hog",
    min_face_height: int = 80,
    blur_threshold: float = 80.0,
) -> dict:
    """Detect and validate faces for the member capture flow."""
    if frame_bgr is None or frame_bgr.size == 0:
        return {
            "face_found": False, "face_count": 0,
            "best_face": None,
            "quality": {"ok": False, "reason": "Empty frame",
                        "height": 0, "sharpness": 0.0, "score": 0.0},
            "luminance": 0.0,
            "message": "Empty frame received.",
        }

    # ── Measure luminance BEFORE preprocessing ────────────
    lum = frame_luminance(frame_bgr)

    # ── PREPROCESS (enhance contrast for low light) ───────
    enhanced_bgr = preprocess_frame(frame_bgr)

    # ── CRITICAL FIX: convert BGR → RGB before detection ──
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    frame_detect_rgb = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2RGB)
    logger.debug(
        "Capture detection attempt: bgr_shape=%s detect_shape=%s scale=%.2f luminance=%.1f",
        getattr(frame_bgr, "shape", None),
        getattr(frame_detect_rgb, "shape", None),
        scale,
        lum,
    )

    # ── DETECT faces ──────────────────────────────────────
    inv_scale = 1.0 / scale
    detector_counts = {"dnn_haar": 0, "hog": 0}
    locations = [
        (f["top"], f["right"], f["bottom"], f["left"])
        for f in detect_faces_opencv(enhanced_bgr, min_confidence=0.45, min_face_size=40)
    ]
    detector_counts["dnn_haar"] = len(locations)
    if not locations and FACE_RECOGNITION_AVAILABLE:
        small_rgb = cv2.resize(frame_detect_rgb, (0, 0), fx=scale, fy=scale)
        locations = [
            tuple(int(v * inv_scale) for v in loc)
            for loc in face_recognition.face_locations(small_rgb, model=model)
        ]
        detector_counts["hog"] = len(locations)
    face_count = len(locations)

    if face_count == 0:
        logger.debug(
            "Capture detection failure: reason=no_detection_at_scale scale=%.2f luminance=%.1f detectors=%s",
            scale,
            lum,
            detector_counts,
        )
        return {
            "face_found": False, "face_count": 0,
            "best_face": None,
            "quality": {"ok": False, "reason": "No face detected",
                        "height": 0, "sharpness": 0.0, "score": 0.0},
            "luminance": lum,
            "detectors": detector_counts,
            "message": _no_face_message(lum),
        }

    # ── FIX: select largest face (best quality) ───────────
    best_loc   = max(locations, key=lambda loc: (loc[2] - loc[0]) * (loc[1] - loc[3]))
    top, right, bottom, left = [int(v) for v in best_loc]

    # ── QUALITY VALIDATION ────────────────────────────────
    quality = check_face_quality(
        frame_rgb, top, right, bottom, left,
        min_height=min_face_height,
        blur_threshold=blur_threshold,
    )

    logger.debug(
        "Capture detection result: faces=%d largest_height=%d sharpness=%.1f ok=%s detectors=%s",
        face_count,
        bottom - top,
        quality.get("sharpness", 0.0),
        quality["ok"],
        detector_counts,
    )

    return {
        "face_found": quality["ok"],
        "face_count": face_count,
        "best_face":  {"top": top, "right": right, "bottom": bottom, "left": left,
                       "quality": quality} if quality["ok"] else None,
        "quality":    quality,
        "luminance":  round(lum, 1),
        "detectors": detector_counts,
        "message":    quality["reason"] if not quality["ok"] else _ok_message(quality, lum),
    }


def _no_face_message(lum: float) -> str:
    if lum < 50:
        return "Face not detected — lighting too dark. Add more light."
    if lum < 80:
        return "Face not detected — low light. Improve lighting."
    return "Face not detected — look directly at the camera."


def _ok_message(quality: dict, lum: float) -> str:
    score = quality["score"]
    if score >= 0.8:
        return f"Face detected — excellent quality ({score:.0%})"
    if score >= 0.6:
        return f"Face detected — good quality ({score:.0%})"
    return f"Face detected — acceptable quality ({score:.0%}) — try to get closer"


# ─────────────────────────────────────────────
#  PUBLIC API — debug draw
# ─────────────────────────────────────────────
def draw_debug(
    frame_bgr: np.ndarray,
    detection_result: dict,
    stability_key: str = "default",
) -> np.ndarray:
    """
    Draw debug overlay on a BGR frame:
    - Green box around detected face
    - Quality metrics text
    - Luminance indicator
    - Stability counter bar

    Returns annotated BGR frame (copy).
    """
    out = frame_bgr.copy()
    h, w = out.shape[:2]

    lum      = detection_result.get("luminance", 0)
    quality  = detection_result.get("quality", {})
    bf       = detection_result.get("best_face")
    stable_state = get_stability_progress(stability_key)
    stable_hits = stable_state["hits"]
    stable_window = stable_state["window_size"]
    stable_required = stable_state["required_hits"]

    # ── Face bounding box ─────────────────────────────────
    if bf:
        top, right, bottom, left = bf["top"], bf["right"], bf["bottom"], bf["left"]
        color = (0, 230, 80) if quality.get("ok") else (0, 80, 255)
        cv2.rectangle(out, (left, top), (right, bottom), color, 2)

        label = (f"H:{quality.get('height', 0)}px "
                 f"Blur:{quality.get('sharpness', 0):.0f} "
                 f"Score:{quality.get('score', 0):.0%}")
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(out, (left, top - th - 8), (left + tw + 6, top), color, -1)
        cv2.putText(out, label, (left + 3, top - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)

    # ── HUD bar at top ────────────────────────────────────
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (w, 48), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, out, 0.4, 0, out)

    # Luminance indicator
    lum_color = (0, 200, 80) if lum >= 80 else (0, 150, 255) if lum >= 50 else (0, 50, 255)
    cv2.putText(out, f"LUM:{lum:.0f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, lum_color, 1, cv2.LINE_AA)

    # Stability counter bar
    bar_w = int((stable_hits / max(stable_window, 1)) * 120)
    bar_w = min(bar_w, 120)
    bar_color = (0, 230, 80) if stable_state["stable"] else (0, 180, 255)
    cv2.rectangle(out, (w - 140, 14), (w - 20, 34), (40, 40, 40), -1)
    cv2.rectangle(out, (w - 140, 14), (w - 140 + bar_w, 34), bar_color, -1)
    cv2.putText(out, f"STABLE:{stable_hits}/{stable_required}", (w - 140, 44),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1, cv2.LINE_AA)

    # Message
    msg = detection_result.get("message", "")
    msg_color = (0, 230, 80) if detection_result.get("face_found") else (80, 130, 255)
    cv2.putText(out, msg, (130, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, msg_color, 1, cv2.LINE_AA)

    return out


# ─────────────────────────────────────────────
#  PUBLIC API — add single face (hot-add)
# ─────────────────────────────────────────────
def add_face(uid: str, name: str, image_path: str) -> bool:
    """Add one face encoding without full reload (incremental)."""
    if not FACE_RECOGNITION_AVAILABLE:
        return False
    try:
        img  = face_recognition.load_image_file(image_path)   # returns RGB
        encs = face_recognition.face_encodings(img)
        if not encs:
            logger.warning("No face in %s — not added.", image_path)
            return False
        _encodings.append(encs[0])
        _uids.append(uid)
        _names.append(name)
        _save_cache()
        logger.info("Face added for uid=%s", uid)
        return True
    except Exception as e:
        logger.warning("add_face error: %s", e)
        return False


def get_encoding_count() -> int:
    return len(_encodings)


def is_available() -> bool:
    return FACE_RECOGNITION_AVAILABLE and _loaded
