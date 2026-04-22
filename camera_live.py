"""
============================================================
  FSSM v3.0 — Single-Camera Live Recognition
  ────────────────────────────────────────────
  Standalone script (python camera_live.py).
  Integrates: YOLO + DeepSORT + FaceRecognition + ReID.

  Press Q to quit.
============================================================
"""

import os
import sys
import time
import logging
import threading

import cv2
import numpy as np

# ── Local modules ─────────────────────────────────────────
import config as cfg
import detector
import tracker as trk_module
import face_module
import reid as reid_module
import utils

logger = logging.getLogger("unisec.camera_live")


# ─────────────────────────────────────────────
#  Startup — load all models
# ─────────────────────────────────────────────
def init_pipeline() -> dict:
    """Load models, return capability flags."""
    caps = {"yolo": False, "face": False, "reid": False}

    # YOLO
    caps["yolo"] = detector.load_model(
        weights=cfg.YOLO_WEIGHTS, fp16=cfg.YOLO_FP16
    )

    # Face recognition
    if face_module.FACE_RECOGNITION_AVAILABLE:
        n = face_module.load_known_faces()
        caps["face"] = n > 0
        logger.info("Face module: %d encodings", n)
    else:
        logger.warning("Face recognition unavailable.")

    # ReID
    if reid_module.TORCHREID_AVAILABLE if hasattr(reid_module, "TORCHREID_AVAILABLE") else False:
        ok = reid_module.load_model(cfg.REID_BACKBONE)
        if ok:
            n = reid_module.build_reference_db()
            caps["reid"] = n > 0
            logger.info("ReID module: %d UIDs indexed", n)
    else:
        logger.warning("ReID (torchreid) unavailable.")

    logger.info("Pipeline capabilities: %s", caps)
    return caps


# ─────────────────────────────────────────────
#  Per-track state
# ─────────────────────────────────────────────
class TrackState:
    def __init__(self):
        self.uid:            str   = None
        self.name:           str   = "Unknown"
        self.confidence:     float = 0.0
        self.method:         str   = "none"
        self.unknown_frames: int   = 0
        self.last_checked:   float = 0.0  # time.monotonic()


# ─────────────────────────────────────────────
#  Main camera loop
# ─────────────────────────────────────────────
def run(camera_source=None):
    if camera_source is None:
        camera_source = cfg.CAMERA_INDEX

    caps    = init_pipeline()
    tracker = trk_module.PersonTracker(
        max_age=cfg.DEEPSORT_MAX_AGE,
        min_hits=cfg.DEEPSORT_MIN_HITS,
        iou_threshold=cfg.DEEPSORT_IOU_THRESHOLD,
        max_cosine_distance=cfg.DEEPSORT_COSINE_DISTANCE,
    )

    thresholds = cfg.THRESHOLDS[cfg.DEFAULT_THRESHOLD_PROFILE]
    track_states: dict[int, TrackState] = {}

    cap = cv2.VideoCapture(camera_source, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        logger.error("Cannot open camera source %s", camera_source)
        return

    logger.info("Camera %s opened. Press Q to quit.", camera_source)

    frame_count = 0
    fps_counter = 0
    fps_ts      = time.monotonic()
    fps_display = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.05)
            continue

        frame_count  += 1
        fps_counter  += 1
        elapsed = time.monotonic() - fps_ts
        if elapsed >= 1.0:
            fps_display = fps_counter / elapsed
            fps_counter = 0
            fps_ts      = time.monotonic()

        run_recognition = (frame_count % cfg.RECOGNITION_EVERY_N_FRAMES == 0)

        # ── Detection ─────────────────────────────────────
        if not caps["yolo"]:
            utils.draw_hud(frame, camera_id=camera_source, fps=fps_display)
            cv2.imshow(f"{cfg.WINDOW_PREFIX} Camera {camera_source}", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue

        detections = detector.detect_persons(
            frame, conf_threshold=cfg.YOLO_CONF, imgsz=cfg.YOLO_IMGSZ
        )

        # ── Tracking ──────────────────────────────────────
        tracks = tracker.update(detections, frame)
        active_ids = {t["track_id"] for t in tracks}
        tracker.clear_stale(active_ids)

        # ── Recognition (every N frames) ──────────────────
        if run_recognition:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            for t in tracks:
                tid = t["track_id"]
                if tid not in track_states:
                    track_states[tid] = TrackState()
                state = track_states[tid]
                now   = time.monotonic()

                # Skip if identity cached and still fresh
                if (state.uid is not None
                        and state.confidence >= cfg.IDENTITY_CACHE_CONF_MIN
                        and (now - state.last_checked) < cfg.IDENTITY_CACHE_TTL_S):
                    continue

                x1, y1, x2, y2 = t["x1"], t["y1"], t["x2"], t["y2"]
                crop_bgr = utils.crop_from_box(frame, x1, y1, x2, y2)
                if crop_bgr.size == 0:
                    continue

                # --- Face recognition on the track region ---
                face_result = None
                if caps["face"]:
                    face_results = face_module.recognize_faces(
                        frame_rgb,
                        tolerance=cfg.FACE_TOLERANCE,
                        model=cfg.FACE_MODEL,
                        scale=cfg.FACE_SCALE,
                    )
                    # Find face result overlapping this track's bounding box
                    for fr in face_results:
                        fx = (fr["left"] + fr["right"]) // 2
                        fy = (fr["top"]  + fr["bottom"]) // 2
                        if x1 <= fx <= x2 and y1 <= fy <= y2:
                            face_result = fr
                            break

                # --- ReID on the full-body crop ---
                reid_result = None
                if caps["reid"] and reid_module.is_available():
                    reid_result = reid_module.identify_person(
                        crop_bgr, threshold=cfg.REID_THRESHOLD
                    )

                # --- Fuse decision ---
                decision = utils.decide_identity(
                    face_result, reid_result,
                    face_threshold=thresholds["face"],
                    reid_threshold=thresholds["reid"],
                )

                state.uid        = decision["uid"]
                state.name       = decision["name"]
                state.confidence = decision["confidence"]
                state.method     = decision["method"]
                state.last_checked = now

                if state.uid is None:
                    state.unknown_frames += 1
                    if state.unknown_frames >= cfg.INTRUDER_FRAMES_THRESHOLD:
                        utils.save_intruder(frame, uid="unknown")
                        state.unknown_frames = 0
                else:
                    state.unknown_frames = 0

        # ── Draw results ───────────────────────────────────
        for t in tracks:
            tid   = t["track_id"]
            state = track_states.get(tid)
            name  = state.name       if state else "Unknown"
            uid   = state.uid        if state else None
            conf  = state.confidence if state else 0.0
            meth  = state.method     if state else "none"

            utils.draw_person(
                frame,
                t["x1"], t["y1"], t["x2"], t["y2"],
                name=name, uid=uid,
                confidence=conf, method=meth,
                track_id=tid if cfg.SHOW_TRACK_ID else None,
                show_conf=cfg.SHOW_CONFIDENCE,
            )

        utils.draw_hud(
            frame,
            camera_id=camera_source,
            person_count=len(tracks),
            fps=fps_display,
        )

        cv2.imshow(f"{cfg.WINDOW_PREFIX} Camera {camera_source}", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    logger.info("Camera %s stopped.", camera_source)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    src = sys.argv[1] if len(sys.argv) > 1 else cfg.CAMERA_INDEX
    if isinstance(src, str) and src.isdigit():
        src = int(src)
    run(src)
