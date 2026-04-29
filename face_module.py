"""
Face detection & recognition module — DeepFace backend.
Drops in as a replacement for the dlib/face_recognition version.
No CMake, no C++ build tools required.

pip install deepface tf-keras opencv-python
"""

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
    from deepface import DeepFace
    DEEPFACE_AVAILABLE = True
    logger.info("DeepFace loaded successfully.")
except ImportError:
    DEEPFACE_AVAILABLE = False
    logger.warning("deepface not installed — run: pip install deepface tf-keras")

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

# ── DeepFace settings ─────────────────────────────────────
DEEPFACE_MODEL     = "Facenet512"   # best accuracy; alternatives: "ArcFace", "Facenet"
DEEPFACE_DETECTOR  = "opencv"       # fast; alternatives: "retinaface", "mtcnn"
DEEPFACE_DISTANCE  = "cosine"       # "cosine" or "euclidean_l2"

# ── Module state ──────────────────────────────────────────
_embeddings: list = []   # list of np.ndarray
_uids:       list = []
_names:      list = []
_loaded:     bool = False

STABILITY_WINDOW       = 10
STABILITY_MIN_HITS     = 6
STABILITY_RESET_MISSES = 8

_stability_counters: dict = {}


# ─────────────────────────────────────────────
#  OPENCV FACE DETECTOR (always available)
# ─────────────────────────────────────────────
_haar_frontal = None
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
        logger.info("Haar cascade detector loaded.")
except Exception as e:
    logger.warning("Haar cascade init failed: %s", e)


def detect_faces_opencv(
    frame_bgr: np.ndarray,
    min_face_size: int = 40,
) -> list[dict]:
    """Detect faces using Haar cascade. Returns list of bbox dicts."""
    if frame_bgr is None or frame_bgr.size == 0 or not _HAAR_AVAILABLE:
        return []
    results = []
    try:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        faces = _haar_frontal.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5,
            minSize=(min_face_size, min_face_size),
        )
        for (x, y, fw, fh) in faces:
            results.append({
                "top": y, "right": x + fw, "bottom": y + fh, "left": x,
                "confidence": 0.75, "method": "haar_frontal",
            })
    except Exception as e:
        logger.debug("Haar detection error: %s", e)
    return results


# ─────────────────────────────────────────────
#  PREPROCESSING — CLAHE contrast enhancement
# ─────────────────────────────────────────────
def preprocess_frame(frame_bgr: np.ndarray) -> np.ndarray:
    if frame_bgr is None or frame_bgr.size == 0:
        return frame_bgr
    blurred = cv2.GaussianBlur(frame_bgr, (3, 3), 0)
    lab = cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l)
    lab_enhanced = cv2.merge([l_enhanced, a, b])
    enhanced = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)
    mean_lum = float(np.mean(l))
    if mean_lum < 80:
        alpha = 1.0 + (80 - mean_lum) / 80 * 0.6
        beta  = int((80 - mean_lum) * 0.4)
        enhanced = cv2.convertScaleAbs(enhanced, alpha=alpha, beta=beta)
    return enhanced


# ─────────────────────────────────────────────
#  QUALITY CHECKS
# ─────────────────────────────────────────────
def check_face_quality(
    frame_bgr: np.ndarray,
    top: int, right: int, bottom: int, left: int,
    min_height: int = 80,
    blur_threshold: float = 80.0,
) -> dict:
    face_h = bottom - top
    face_w = right  - left
    h, w   = frame_bgr.shape[:2]

    if face_h < min_height:
        return {"ok": False, "reason": f"Face too small ({face_h}px). Move closer.",
                "height": face_h, "sharpness": 0.0, "score": 0.0}

    center_x = (left + right) / 2.0
    center_y = (top + bottom) / 2.0
    if not (w * 0.20 <= center_x <= w * 0.80 and h * 0.15 <= center_y <= h * 0.85):
        return {"ok": False, "reason": "Face not centered. Align your face.",
                "height": face_h, "sharpness": 0.0, "score": 0.0}

    t = max(0, top);  b = min(h, bottom)
    ll = max(0, left); r = min(w, right)
    face_crop = frame_bgr[t:b, ll:r]
    if face_crop.size == 0:
        return {"ok": False, "reason": "Empty face crop.",
                "height": 0, "sharpness": 0.0, "score": 0.0}

    gray_crop = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
    sharpness  = float(cv2.Laplacian(gray_crop, cv2.CV_64F).var())
    if sharpness < blur_threshold:
        return {"ok": False, "reason": f"Face is blurry ({sharpness:.1f}). Hold still.",
                "height": face_h, "sharpness": sharpness, "score": 0.0}

    size_score     = min(1.0, face_h / 200.0)
    sharpness_score = min(1.0, sharpness / 300.0)
    score = size_score * 0.5 + sharpness_score * 0.5
    return {"ok": True, "reason": "OK", "height": face_h,
            "sharpness": sharpness, "score": round(score, 3)}


def frame_luminance(frame_bgr: np.ndarray) -> float:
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
        return {"hits": 0, "window_size": STABILITY_WINDOW,
                "required_hits": STABILITY_MIN_HITS,
                "reset_after_misses": STABILITY_RESET_MISSES, "stable": False}
    hits = sum(1 for item in state["history"] if item)
    return {
        "hits": hits,
        "window_size": state["window_size"],
        "required_hits": state["required_hits"],
        "reset_after_misses": state["reset_after_misses"],
        "stable": len(state["history"]) >= state["required_hits"] and hits >= state["required_hits"],
    }


# ─────────────────────────────────────────────
#  EMBEDDING HELPERS (DeepFace)
# ─────────────────────────────────────────────
def _get_embedding(image_path: str) -> Optional[np.ndarray]:
    """Extract a single face embedding from an image file."""
    if not DEEPFACE_AVAILABLE:
        return None
    try:
        result = DeepFace.represent(
            img_path=image_path,
            model_name=DEEPFACE_MODEL,
            detector_backend=DEEPFACE_DETECTOR,
            enforce_detection=True,
            align=True,
        )
        if result:
            return np.array(result[0]["embedding"], dtype=np.float32)
    except Exception as e:
        logger.debug("Embedding failed for %s: %s", image_path, e)
    return None


def _get_embedding_from_array(frame_bgr: np.ndarray) -> Optional[np.ndarray]:
    """Extract embedding from a BGR numpy array (pre-cropped face)."""
    if not DEEPFACE_AVAILABLE or frame_bgr is None:
        return None
    if frame_bgr.size == 0 or min(frame_bgr.shape[:2]) < 20:
        return None
    try:
        # FIX: enforce_detection=False — the face was already detected/cropped
        # FIX: detector_backend="skip" — skip redundant face detection on crop
        result = DeepFace.represent(
            img_path=frame_bgr,
            model_name=DEEPFACE_MODEL,
            detector_backend="skip",
            enforce_detection=False,
            align=False,
        )
        if result:
            return np.array(result[0]["embedding"], dtype=np.float32)
    except Exception as e:
        logger.debug("Embedding (array) failed: %s", e)
    return None


def _cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine distance in [0, 2]; 0 = identical."""
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 1.0
    return float(1.0 - np.dot(a, b) / (na * nb))


# ─────────────────────────────────────────────
#  CACHE HELPERS
# ─────────────────────────────────────────────
def _compute_assets_hash() -> str:
    h = hashlib.md5()
    if not os.path.isdir(ASSETS_DIR):
        return h.hexdigest()
    for root, _, files in os.walk(ASSETS_DIR):
        for fname in sorted(files):
            if os.path.splitext(fname)[1].lower() in IMAGE_EXTENSIONS:
                path = os.path.join(root, fname)
                h.update(fname.encode())
                h.update(str(os.path.getsize(path)).encode())
                h.update(str(os.path.getmtime(path)).encode())
    return h.hexdigest()


def _load_cache() -> bool:
    if not os.path.exists(CACHE_FILE):
        return False
    try:
        with open(CACHE_FILE, "rb") as f:
            data = pickle.load(f)
        if not isinstance(data, dict) or "embeddings" not in data:
            return False
        stored_hash = data.get("hash", "")
        if stored_hash and stored_hash != _compute_assets_hash():
            logger.info("Assets changed — face cache invalidated.")
            return False
        global _embeddings, _uids, _names
        _embeddings = data["embeddings"]
        _uids       = data["uids"]
        _names      = data["names"]
        logger.info("Loaded %d face embeddings from cache.", len(_embeddings))
        return True
    except Exception as e:
        logger.warning("Cache load failed: %s", e)
        return False


def _save_cache():
    try:
        with open(CACHE_FILE, "wb") as f:
            pickle.dump({
                "hash":       _compute_assets_hash(),
                "embeddings": _embeddings,
                "uids":       _uids,
                "names":      _names,
            }, f)
        logger.info("Face cache saved (%d entries).", len(_embeddings))
    except Exception as e:
        logger.warning("Cache save failed: %s", e)


# ─────────────────────────────────────────────
#  BUILD FROM ASSETS
# ─────────────────────────────────────────────
def _build_from_assets() -> int:
    global _embeddings, _uids, _names
    _embeddings, _uids, _names = [], [], []

    if not DEEPFACE_AVAILABLE:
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
            emb = _get_embedding(img_path)
            if emb is None:
                logger.debug("No face in %s — skipped.", img_path)
                continue
            _embeddings.append(emb)
            _uids.append(uid)
            _names.append(name)

    logger.info("Built %d embeddings from assets/.", len(_embeddings))
    return len(_embeddings)


# ─────────────────────────────────────────────
#  PUBLIC API — load
# ─────────────────────────────────────────────
def load_known_faces(force_reload: bool = False) -> int:
    global _loaded
    if not DEEPFACE_AVAILABLE:
        _loaded = True
        return 0
    if not force_reload and _load_cache():
        _loaded = True
        return len(_embeddings)
    logger.info("Building face embeddings from assets/ using DeepFace (%s)…", DEEPFACE_MODEL)
    n = _build_from_assets()
    if n > 0:
        _save_cache()
    _loaded = True
    return n


# ─────────────────────────────────────────────
#  PUBLIC API — recognize (real-time stream)
# ─────────────────────────────────────────────
# Cosine distance threshold for a match (lower = stricter).
# Facenet512 cosine: ~0.30 is a good threshold for aligned, ~0.55 for unaligned crops.
MATCH_THRESHOLD = float(os.getenv("DEEPFACE_THRESHOLD", "0.55"))


def recognize_faces(
    frame_bgr: np.ndarray,
    tolerance: float = 0.62,   # kept for API compat; MATCH_THRESHOLD used internally
    model: str = "hog",
    scale: float = 0.75,
    preprocess: bool = True,
    max_faces: int = 2,        # FIX: limit faces processed per frame for speed
) -> list[dict]:
    """
    Recognize faces in a BGR frame (real-time).

    FPS-optimized: processes only the N largest faces to avoid CPU stall.
    Returns list of dicts: uid, name, confidence, top, right, bottom, left.
    """
    if not DEEPFACE_AVAILABLE or not _loaded or not _embeddings:
        return []

    if preprocess:
        frame_bgr = preprocess_frame(frame_bgr)

    # Detect faces first with OpenCV (fast)
    face_boxes = detect_faces_opencv(frame_bgr, min_face_size=50)

    if not face_boxes:
        return []

    # FIX: Sort by area descending and only process top N faces
    # This prevents the CPU from stalling when 6+ people are in frame
    face_boxes.sort(
        key=lambda b: (b["bottom"] - b["top"]) * (b["right"] - b["left"]),
        reverse=True,
    )
    face_boxes = face_boxes[:max_faces]

    results = []
    h, w = frame_bgr.shape[:2]

    for box in face_boxes:
        top, right, bottom, left = box["top"], box["right"], box["bottom"], box["left"]
        t = max(0, top);  b = min(h, bottom)
        ll = max(0, left); r = min(w, right)

        # FIX: Skip faces that are too small for reliable embedding
        face_h = b - t
        face_w = r - ll
        if face_h < 50 or face_w < 50:
            continue

        # FIX: Add padding around the crop for better embedding quality
        pad = int(max(face_h, face_w) * 0.15)
        t_pad = max(0, t - pad)
        b_pad = min(h, b + pad)
        l_pad = max(0, ll - pad)
        r_pad = min(w, r + pad)
        crop = frame_bgr[t_pad:b_pad, l_pad:r_pad]

        if crop.size == 0:
            continue

        # FIX: Resize crop to standard input size for consistent embeddings
        crop_resized = cv2.resize(crop, (160, 160), interpolation=cv2.INTER_AREA)

        emb = _get_embedding_from_array(crop_resized)
        if emb is None:
            results.append({"uid": None, "name": "Unknown", "confidence": 0.0,
                             "top": top, "right": right, "bottom": bottom, "left": left})
            continue

        # Compare against known embeddings
        emb_arr = np.array(_embeddings)
        # Vectorized cosine distance — much faster than per-item loop
        norms_known = np.linalg.norm(emb_arr, axis=1, keepdims=True)
        norm_emb    = np.linalg.norm(emb)
        if norm_emb == 0:
            continue
        cosines  = emb_arr @ emb / (norms_known.flatten() * norm_emb + 1e-9)
        distances = 1.0 - cosines
        best_idx  = int(np.argmin(distances))
        best_dist = float(distances[best_idx])

        threshold = MATCH_THRESHOLD
        if best_dist > threshold:
            results.append({"uid": None, "name": "Unknown", "confidence": 0.0,
                             "top": top, "right": right, "bottom": bottom, "left": left})
            continue

        # Confidence: 1.0 when dist=0, 0.0 when dist=threshold
        confidence = float(np.clip(1.0 - best_dist / threshold, 0.0, 1.0))
        results.append({
            "uid":        _uids[best_idx],
            "name":       _names[best_idx],
            "confidence": round(confidence, 3),
            "top": top, "right": right, "bottom": bottom, "left": left,
        })

    return results


# ─────────────────────────────────────────────
#  PUBLIC API — detect for capture
# ─────────────────────────────────────────────
def detect_faces_for_capture(
    frame_bgr: np.ndarray,
    scale: float = 0.75,
    model: str = "hog",
    min_face_height: int = 80,
    blur_threshold: float = 80.0,
) -> dict:
    if frame_bgr is None or frame_bgr.size == 0:
        return {
            "face_found": False, "face_count": 0, "best_face": None,
            "quality": {"ok": False, "reason": "Empty frame",
                        "height": 0, "sharpness": 0.0, "score": 0.0},
            "luminance": 0.0, "message": "Empty frame received.",
        }

    lum = frame_luminance(frame_bgr)
    enhanced = preprocess_frame(frame_bgr)
    face_boxes = detect_faces_opencv(enhanced, min_face_size=40)
    face_count = len(face_boxes)

    if face_count == 0:
        return {
            "face_found": False, "face_count": 0, "best_face": None,
            "quality": {"ok": False, "reason": "No face detected",
                        "height": 0, "sharpness": 0.0, "score": 0.0},
            "luminance": lum, "message": _no_face_message(lum),
        }

    # Pick largest face
    best_box = max(face_boxes, key=lambda b: (b["bottom"] - b["top"]) * (b["right"] - b["left"]))
    top, right, bottom, left = (int(best_box[k]) for k in ("top", "right", "bottom", "left"))

    quality = check_face_quality(
        frame_bgr, top, right, bottom, left,
        min_height=min_face_height,
        blur_threshold=blur_threshold,
    )

    return {
        "face_found": quality["ok"],
        "face_count": face_count,
        "best_face":  {"top": top, "right": right, "bottom": bottom, "left": left,
                       "quality": quality} if quality["ok"] else None,
        "quality":    quality,
        "luminance":  round(lum, 1),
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
    return f"Face detected — acceptable quality ({score:.0%})"


# ─────────────────────────────────────────────
#  PUBLIC API — debug draw
# ─────────────────────────────────────────────
def draw_debug(
    frame_bgr: np.ndarray,
    detection_result: dict,
    stability_key: str = "default",
) -> np.ndarray:
    out = frame_bgr.copy()
    h, w = out.shape[:2]
    lum     = detection_result.get("luminance", 0)
    quality = detection_result.get("quality", {})
    bf      = detection_result.get("best_face")
    stable_state = get_stability_progress(stability_key)
    stable_hits  = stable_state["hits"]
    stable_req   = stable_state["required_hits"]

    if bf:
        top, right, bottom, left = bf["top"], bf["right"], bf["bottom"], bf["left"]
        color = (0, 230, 80) if quality.get("ok") else (0, 80, 255)
        cv2.rectangle(out, (left, top), (right, bottom), color, 2)
        label = f"H:{quality.get('height',0)}px Blur:{quality.get('sharpness',0):.0f} Score:{quality.get('score',0):.0%}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(out, (left, top - th - 8), (left + tw + 6, top), color, -1)
        cv2.putText(out, label, (left + 3, top - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)

    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (w, 48), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, out, 0.4, 0, out)

    lum_color = (0, 200, 80) if lum >= 80 else (0, 150, 255) if lum >= 50 else (0, 50, 255)
    cv2.putText(out, f"LUM:{lum:.0f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, lum_color, 1, cv2.LINE_AA)
    bar_w     = min(120, int((stable_hits / max(stable_state["window_size"], 1)) * 120))
    bar_color = (0, 230, 80) if stable_state["stable"] else (0, 180, 255)
    cv2.rectangle(out, (w - 140, 14), (w - 20, 34), (40, 40, 40), -1)
    cv2.rectangle(out, (w - 140, 14), (w - 140 + bar_w, 34), bar_color, -1)
    cv2.putText(out, f"STABLE:{stable_hits}/{stable_req}", (w - 140, 44),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1, cv2.LINE_AA)
    msg       = detection_result.get("message", "")
    msg_color = (0, 230, 80) if detection_result.get("face_found") else (80, 130, 255)
    cv2.putText(out, msg, (130, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, msg_color, 1, cv2.LINE_AA)
    return out


# ─────────────────────────────────────────────
#  PUBLIC API — incremental add
# ─────────────────────────────────────────────
def add_face(uid: str, name: str, image_path: str) -> bool:
    if not DEEPFACE_AVAILABLE:
        return False
    emb = _get_embedding(image_path)
    if emb is None:
        logger.warning("No face in %s — not added.", image_path)
        return False
    _embeddings.append(emb)
    _uids.append(uid)
    _names.append(name)
    _save_cache()
    logger.info("Face added for uid=%s", uid)
    return True


def get_encoding_count() -> int:
    return len(_embeddings)


def is_available() -> bool:
    return DEEPFACE_AVAILABLE and _loaded
