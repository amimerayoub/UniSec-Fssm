"""Centralized runtime configuration for UniSec/FSSM v4."""

from __future__ import annotations
import os


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ── Detection (YOLO) ──────────────────────────────────────
YOLO_WEIGHTS = os.getenv("YOLO_WEIGHTS", "yolov8n.pt")
YOLO_CONF    = _env_float("YOLO_CONF", 0.45)
YOLO_IMGSZ   = _env_int("YOLO_IMGSZ", 640)
YOLO_FP16    = _env_bool("YOLO_FP16", False)

# ── Camera ────────────────────────────────────────────────
CAMERA_INDEX   = os.getenv("CAMERA_INDEX", "0")
AUTO_START_CAMERA = _env_bool("AUTO_START_CAMERA", False)
_raw_indices   = os.getenv("CAMERA_INDICES", str(CAMERA_INDEX))
CAMERA_INDICES = []
for token in _raw_indices.split(","):
    token = token.strip()
    if not token:
        continue
    try:
        CAMERA_INDICES.append(int(token))
    except ValueError:
        CAMERA_INDICES.append(token)
if not CAMERA_INDICES:
    CAMERA_INDICES = [CAMERA_INDEX]

# ── Face Recognition ──────────────────────────────────────
FACE_MODEL     = os.getenv("FACE_MODEL", "hog")
FACE_TOLERANCE = _env_float("FACE_TOLERANCE", 0.62)  # FIXED: was 0.55
FACE_SCALE     = _env_float("FACE_SCALE", 0.75)    # FIXED: was 0.50

# ── Re-identification ─────────────────────────────────────
REID_BACKBONE  = os.getenv("REID_BACKBONE", "osnet_x1_0")
REID_THRESHOLD = _env_float("REID_THRESHOLD", 0.70)
REID_LOAD_ASYNC = _env_bool("REID_LOAD_ASYNC", True)

# ── DeepSORT ──────────────────────────────────────────────
DEEPSORT_MAX_AGE          = _env_int("DEEPSORT_MAX_AGE", 30)
DEEPSORT_MIN_HITS         = _env_int("DEEPSORT_MIN_HITS", 3)
DEEPSORT_IOU_THRESHOLD    = _env_float("DEEPSORT_IOU_THRESHOLD", 0.30)
DEEPSORT_COSINE_DISTANCE  = _env_float("DEEPSORT_COSINE_DISTANCE", 0.40)

# ── Identity cache & intruder logic ───────────────────────
RECOGNITION_EVERY_N_FRAMES  = _env_int("RECOGNITION_EVERY_N_FRAMES", 3)   # FIXED: was 10
IDENTITY_CACHE_CONF_MIN      = _env_float("IDENTITY_CACHE_CONF_MIN", 0.55)  # FIXED: was 0.75
IDENTITY_CACHE_TTL_S         = _env_float("IDENTITY_CACHE_TTL_S", 8.0)   # FIXED: was 2.5
INTRUDER_FRAMES_THRESHOLD    = _env_int("INTRUDER_FRAMES_THRESHOLD", 25)  # FIXED: was 15
INTRUDERS_DIR                = os.path.join(BASE_DIR, "intruders")

# ── New member capture ────────────────────────────────────
CAPTURE_COUNT        = _env_int("CAPTURE_COUNT", 15)      # frames to capture per member
CAPTURE_INTERVAL_S   = _env_float("CAPTURE_INTERVAL_S", 0.4)
CAPTURE_FACE_SCALE   = _env_float("CAPTURE_FACE_SCALE", 0.75)
CAPTURE_STABILITY_WINDOW = _env_int("CAPTURE_STABILITY_WINDOW", 10)
CAPTURE_STABILITY_HITS = _env_int("CAPTURE_STABILITY_HITS", 6)
CAPTURE_STABILITY_RESET_MISSES = _env_int("CAPTURE_STABILITY_RESET_MISSES", 8)

# ── Telegram ──────────────────────────────────────────────
TELEGRAM_BOT_TOKEN   = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID     = os.getenv("TELEGRAM_CHAT_ID", "")
TELEGRAM_COOLDOWN_S  = _env_float("TELEGRAM_COOLDOWN_S", 30.0)

# ── Display ───────────────────────────────────────────────
SHOW_CONFIDENCE = _env_bool("SHOW_CONFIDENCE", True)
SHOW_TRACK_ID   = _env_bool("SHOW_TRACK_ID", True)
WINDOW_PREFIX   = os.getenv("WINDOW_PREFIX", "UniSec v4")

# ── Fusion profiles ───────────────────────────────────────
THRESHOLDS = {
    "balanced": {"face": 0.60, "reid": 0.70},
    "strict":   {"face": 0.72, "reid": 0.78},
    "relaxed":  {"face": 0.50, "reid": 0.62},
}
DEFAULT_THRESHOLD_PROFILE = os.getenv("DEFAULT_THRESHOLD_PROFILE", "balanced")
if DEFAULT_THRESHOLD_PROFILE not in THRESHOLDS:
    DEFAULT_THRESHOLD_PROFILE = "balanced"
