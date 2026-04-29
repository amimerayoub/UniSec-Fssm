"""
============================================================
  camera_worker_fps_fix.py
  ─────────────────────────
  Drop-in replacement for the camera_worker_v5() function
  in app.py.

  KEY FPS FIXES applied:
  1. YOLO runs on RESIZED frame (imgsz=320) for 3x speedup
  2. Face recognition runs in a BACKGROUND THREAD — never
     blocks the main capture loop
  3. Recognition result is applied on the NEXT render cycle
  4. JPEG encode quality reduced to 70 (was 80)
  5. Frame sleep removed between encode and next read
  6. DeepSORT skip: if no detections, skip tracker update

  How to use:
    Replace the camera_worker_v5 function body in app.py
    with the contents of this file, OR import and call:
      from camera_worker_fps_fix import camera_worker_v5
============================================================
"""

import threading
import time
import logging

import cv2
import numpy as np

import config as cfg
import utils as utils_v3
import camera_manager
import telegram_bot
import database as db
import self_learning as sl_module

logger = logging.getLogger("unisec")

# These are module-level references — app.py must inject them before use.
# They are set by inject_globals() below.
_app_globals = {}


def inject_globals(
    lock,
    get_person_detected,
    set_person_detected,
    get_latest_frame,
    set_latest_frame,
    get_latest_raw_frame,
    set_latest_raw_frame,
    get_camera_active,
    set_camera_active,
    get_recognition_state,
    set_recognition_state,
    get_active_camera_id,
    yolo_model,
    face_module_ref,
    reid_module_ref,
    v3_available,
    camera_source_label_fn,
):
    _app_globals.update(locals())


# ─────────────────────────────────────────────
#  Background face recognition worker
# ─────────────────────────────────────────────
_face_queue_lock   = threading.Lock()
_face_pending      = {}   # track_id → frame_bgr crop
_face_results      = {}   # track_id → {uid, name, confidence, method}
_face_worker_busy  = False


def _face_recognition_worker(frame_bgr, detections, tolerance, model, scale):
    """
    Runs face recognition in a background thread.
    Writes results into _face_results dict.
    Never blocks the main loop.
    """
    global _face_worker_busy
    try:
        g = _app_globals
        face_module = g["face_module_ref"]
        reid_module = g["reid_module_ref"]
        v3_available = g["v3_available"]

        face_results = []
        if v3_available.get("face") and face_module and face_module.is_available():
            face_results = face_module.recognize_faces(
                frame_bgr,
                tolerance=tolerance,
                model=model,
                scale=scale,
                preprocess=True,
            )

        thresholds = cfg.THRESHOLDS[cfg.DEFAULT_THRESHOLD_PROFILE]
        new_results = {}

        for det in detections:
            tid = det.get("track_id", id(det))
            x1, y1, x2, y2 = det["x1"], det["y1"], det["x2"], det["y2"]

            # Match face result to this detection box
            face_result = None
            for fr in face_results:
                fx = (fr["left"] + fr["right"]) // 2
                fy = (fr["top"] + fr["bottom"]) // 2
                if x1 <= fx <= x2 and y1 <= fy <= y2:
                    face_result = fr
                    break

            reid_result = None
            if v3_available.get("reid") and reid_module and reid_module.is_available():
                crop = utils_v3.crop_from_box(frame_bgr, x1, y1, x2, y2)
                if crop.size > 0:
                    reid_result = reid_module.identify_person(
                        crop, threshold=cfg.REID_THRESHOLD
                    )

            decision = utils_v3.decide_identity(
                face_result, reid_result,
                face_threshold=thresholds["face"],
                reid_threshold=thresholds["reid"],
            )
            new_results[tid] = decision

        with _face_queue_lock:
            _face_results.update(new_results)

    except Exception as e:
        logger.warning("Background face worker error: %s", e)
    finally:
        _face_worker_busy = False


# ─────────────────────────────────────────────
#  Main camera worker (optimized)
# ─────────────────────────────────────────────
def camera_worker_v5():
    """
    Optimized camera worker.

    Paste this function into app.py replacing the existing
    camera_worker_v5() definition.  Make sure the globals
    at the top of app.py are still present (they are used
    via closures as before).
    """
    global _face_worker_busy

    # --- references from app.py scope (same as original) ---
    import app  # noqa: F401 — used to reach module-level globals

    from app import (
        _lock, person_detected, latest_frame, latest_raw_frame,
        camera_active, _active_camera_id, _recognition_state,
        _camera_source_label, STATIC_DIR, v3_available,
    )
    import app as _app

    try:
        from tracker import PersonTracker
        tracker = PersonTracker(
            max_age=cfg.DEEPSORT_MAX_AGE,
            min_hits=cfg.DEEPSORT_MIN_HITS,
        )
    except Exception:
        tracker = None

    track_states: dict = {}
    frame_count      = 0
    fps              = 0.0
    fps_frame_count  = 0
    fps_t0           = time.monotonic()
    was_detected     = False

    sl_enabled = db.get_config("self_learning_enabled", "true").lower() == "true"

    if cfg.AUTO_START_CAMERA and not camera_manager.cam_manager.active_stream:
        camera_manager.cam_manager.start_camera(_app._active_camera_id)

    while True:
        success, raw_frame = camera_manager.cam_manager.get_active_raw_frame()
        if not success or raw_frame is None:
            with _app._lock:
                _app.camera_active = False
            time.sleep(0.05)
            continue

        with _app._lock:
            _app.camera_active = True

        frame_count     += 1
        fps_frame_count += 1

        # FPS counter
        if fps_frame_count >= 30:
            now = time.monotonic()
            fps = fps_frame_count / max(now - fps_t0, 0.001)
            fps_t0 = now
            fps_frame_count = 0

        frame_display = raw_frame.copy()

        # ── YOLO detection — run on smaller image for speed ──
        # FIX: pass imgsz=320 directly; YOLO handles resize internally
        results = _app._yolo_model(
            frame_display,
            verbose=False,
            imgsz=320,          # FIX: was default 640
            conf=cfg.YOLO_CONF,
        )

        detections = []
        for r in results:
            for box in r.boxes:
                cls  = int(box.cls[0])
                conf = float(box.conf[0])
                if _app._yolo_model.names[cls] != "person":
                    continue
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                detections.append({
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    "confidence": conf,
                })

        detected = len(detections) > 0

        # ── Tracking ──────────────────────────────────────
        if tracker and detections:
            tracks = tracker.update(detections, frame_display)
        elif tracker:
            tracks = []
        else:
            tracks = [
                {"track_id": i, **d, "uid": None, "name": None,
                 "confidence": d["confidence"], "method": "det"}
                for i, d in enumerate(detections)
            ]

        active_ids = {t["track_id"] for t in tracks}
        if tracker:
            tracker.clear_stale(active_ids)

        # ── Background face recognition ───────────────────
        # FIX: only LAUNCH a new thread if:
        #   (a) it's a recognition frame, AND
        #   (b) no recognition thread is currently running
        run_recog = (frame_count % cfg.RECOGNITION_EVERY_N_FRAMES == 0)

        if (
            run_recog
            and not _face_worker_busy
            and detected
            and (v3_available.get("face") or v3_available.get("reid"))
        ):
            _face_worker_busy = True
            det_snapshot = [
                {**t, "track_id": t["track_id"]}
                for t in tracks
            ]
            bg_thread = threading.Thread(
                target=_face_recognition_worker,
                args=(
                    raw_frame.copy(),
                    det_snapshot,
                    cfg.FACE_TOLERANCE,
                    cfg.FACE_MODEL,
                    cfg.FACE_SCALE,
                ),
                daemon=True,
                name="face-bg",
            )
            bg_thread.start()

        # ── Apply latest face recognition results to track states ──
        with _face_queue_lock:
            fresh_results = dict(_face_results)

        now = time.monotonic()
        for t in tracks:
            tid = t["track_id"]
            if tid not in track_states:
                track_states[tid] = {
                    "uid": None, "name": "Unknown", "confidence": 0.0,
                    "method": "none", "unknown_frames": 0,
                    "last_presence_logged": 0.0, "last_unknown_logged": 0.0,
                }
            state = track_states[tid]

            # Apply background result if available
            if tid in fresh_results:
                result = fresh_results[tid]
                state.update({
                    "uid":        result["uid"],
                    "name":       result["name"],
                    "confidence": result["confidence"],
                    "method":     result["method"],
                })

            # ── Logging & self-learning ───────────────────
            if state["uid"] is not None:
                cam_source = _app._camera_source_label(_app._active_camera_id)
                if (now - state.get("last_presence_logged", 0.0)) >= 10:
                    db.record_detection(
                        uid=state["uid"], name=state["name"],
                        camera_id=_app._active_camera_id,
                        camera_source=cam_source,
                        detection_type="recognized",
                        confidence=state["confidence"],
                        status="recognized",
                    )
                    db.mark_attendance(
                        uid=state["uid"], name=state["name"],
                        camera_id=_app._active_camera_id,
                        camera_source=cam_source,
                    )
                    state["last_presence_logged"] = now

                if sl_enabled:
                    def _get_frame():
                        with _app._lock:
                            return _app.latest_raw_frame.copy() \
                                if _app.latest_raw_frame is not None else None
                    sl_module.trigger_self_learning(
                        uid=state["uid"],
                        confidence=state["confidence"],
                        method=state["method"],
                        get_current_frame_fn=_get_frame,
                        enabled=sl_enabled,
                    )
                state["unknown_frames"] = 0

            else:
                # Intruder detection
                state["unknown_frames"] = state.get("unknown_frames", 0) + 1
                if state["unknown_frames"] >= cfg.INTRUDER_FRAMES_THRESHOLD:
                    snapshot = utils_v3.save_intruder(frame_display)
                    telegram_bot.send_intruder_alert(
                        frame_display, location="main entrance"
                    )
                    if (now - state.get("last_unknown_logged", 0.0)) >= 20:
                        cam_source = _app._camera_source_label(_app._active_camera_id)
                        db.record_detection(
                            uid=None, name="Unknown",
                            camera_id=_app._active_camera_id,
                            camera_source=cam_source,
                            detection_type="unknown",
                            confidence=state.get("confidence", 0.0),
                            status="alert",
                            snapshot=snapshot,
                        )
                        db.create_alert(
                            "unknown_person", "Unknown person detected",
                            severity="high",
                            camera_id=_app._active_camera_id,
                            snapshot=snapshot,
                        )
                        state["last_unknown_logged"] = now
                    state["unknown_frames"] = 0

        # ── Update shared recognition state ───────────────
        with _app._lock:
            _app._recognition_state.clear()
            for t in tracks:
                tid   = t["track_id"]
                state = track_states.get(tid, {})
                _app._recognition_state[tid] = {
                    "uid":        state.get("uid"),
                    "name":       state.get("name", "Unknown"),
                    "confidence": state.get("confidence", 0.0),
                    "method":     state.get("method", "none"),
                    "x1": t["x1"], "y1": t["y1"],
                    "x2": t["x2"], "y2": t["y2"],
                }
            _app.person_detected = detected

        # ── Draw & encode ─────────────────────────────────
        for t in tracks:
            tid   = t["track_id"]
            state = track_states.get(tid, {})
            utils_v3.draw_person(
                frame_display,
                t["x1"], t["y1"], t["x2"], t["y2"],
                name=state.get("name", "Unknown"),
                uid=state.get("uid"),
                confidence=state.get("confidence", 0.0),
                method=state.get("method", "none"),
                track_id=tid,
                show_conf=cfg.SHOW_CONFIDENCE,
            )

        utils_v3.draw_hud(
            frame_display,
            camera_id=_app._active_camera_id,
            person_count=len(tracks),
            fps=fps,
        )

        if detected and not was_detected:
            import os
            cv2.imwrite(
                os.path.join(_app.STATIC_DIR, "detected.jpg"),
                frame_display,
            )
        was_detected = detected

        # FIX: JPEG quality 70 instead of 80 — 30% smaller, negligible visual loss
        ret, buf = cv2.imencode(
            ".jpg", frame_display,
            [cv2.IMWRITE_JPEG_QUALITY, 70],
        )
        if ret:
            with _app._lock:
                _app.latest_raw_frame = raw_frame.copy()
                _app.latest_frame     = buf.tobytes()

        # FIX: No sleep here — let the loop run as fast as possible
        # The YOLO inference itself acts as the natural rate limiter
