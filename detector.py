"""
============================================================
  FSSM v3.0 — YOLOv8 Person Detector
  ─────────────────────────────────────
  Thread-safe wrapper around YOLOv8 that filters detections
  to class "person" only and returns (x1,y1,x2,y2) boxes.
  Supports FP16 half-precision on GPU.
============================================================
"""

import logging
import threading
from typing import Optional

import numpy as np

logger = logging.getLogger("unisec.detector")

try:
    from ultralytics import YOLO as _YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    logger.error("ultralytics not installed — detector unavailable.")

_model_lock = threading.Lock()
_model      = None
_use_fp16   = False


def load_model(weights: str = "yolov8n.pt", fp16: bool = False) -> bool:
    """Load YOLOv8 model once. Thread-safe."""
    global _model, _use_fp16
    if not YOLO_AVAILABLE:
        return False
    try:
        logger.info("Loading YOLO model: %s (fp16=%s) ...", weights, fp16)
        _model    = _YOLO(weights)
        _use_fp16 = fp16
        if fp16:
            try:
                _model.half()
            except Exception:
                _use_fp16 = False
        logger.info("YOLO model ready.")
        return True
    except Exception as e:
        logger.error("YOLO load error: %s", e)
        return False


def detect_persons(
    frame: np.ndarray,
    conf_threshold: float = 0.45,
    imgsz: int = 640,
) -> list[dict]:
    """
    Run person detection on a BGR frame.

    Returns list of:
      { x1, y1, x2, y2, confidence, w, h }
    All coordinates in original frame pixels.
    """
    if _model is None:
        return []

    with _model_lock:
        try:
            results = _model(frame, verbose=False, conf=conf_threshold, imgsz=imgsz)
        except Exception as e:
            logger.debug("YOLO inference error: %s", e)
            return []

    persons = []
    for r in results:
        for box in r.boxes:
            cls  = int(box.cls[0])
            conf = float(box.conf[0])
            name = _model.names[cls]
            if name != "person" or conf < conf_threshold:
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            persons.append({
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "confidence": round(conf, 3),
                "w": x2 - x1, "h": y2 - y1,
            })
    return persons


def get_model():
    return _model


def is_available() -> bool:
    return _model is not None
