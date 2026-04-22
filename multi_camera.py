"""
============================================================
  FSSM v3.0 — Multi-Camera Orchestrator
  ───────────────────────────────────────
  Spawns one thread per camera. Each thread runs the full
  YOLO + DeepSORT + Face + ReID pipeline independently.
  A shared result queue feeds the Flask API.

  Usage: python multi_camera.py
  Press Q in any OpenCV window to stop all cameras.
============================================================
"""

import os
import sys
import time
import queue
import logging
import threading
from typing import Optional

import cv2
import numpy as np

import config as cfg
import detector
import tracker as trk_module
import face_module
import reid as reid_module
import utils

logger = logging.getLogger("unisec.multi_camera")

# ── Global result queue (consumed by Flask /api/v1/live) ──
result_queue: queue.Queue = queue.Queue(maxsize=200)

# ── Shared model lock (YOLO shared, one at a time) ────────
_yolo_lock = threading.Lock()

# ── Stop event ────────────────────────────────────────────
_stop_event = threading.Event()


# ─────────────────────────────────────────────
#  Single-camera worker thread
# ─────────────────────────────────────────────
class CameraWorker(threading.Thread):

    def __init__(self, camera_index: int, caps: dict):
        super().__init__(daemon=True, name=f"cam-{camera_index}")
        self.camera_index = camera_index
        self.caps         = caps
        self._tracker     = trk_module.PersonTracker(
            max_age=cfg.DEEPSORT_MAX_AGE,
            min_hits=cfg.DEEPSORT_MIN_HITS,
            iou_threshold=cfg.DEEPSORT_IOU_THRESHOLD,
            max_cosine_distance=cfg.DEEPSORT_COSINE_DISTANCE,
        )
        self._track_states: dict[int, dict] = {}
        self._thresholds = cfg.THRESHOLDS[cfg.DEFAULT_THRESHOLD_PROFILE]

        # Shared frame for MJPEG export
        self.latest_frame: Optional[bytes] = None
        self.person_detected: bool = False
        self._frame_lock = threading.Lock()

        # Heartbeat for watchdog
        self.last_heartbeat: float = time.monotonic()

    def run(self):
        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            logger.error("Cannot open camera %d", self.camera_index)
            return

        logger.info("Camera %d started.", self.camera_index)
        frame_count = 0
        fps_counter = 0
        fps_ts      = time.monotonic()
        fps_display = 0.0

        while not _stop_event.is_set():
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.05)
                continue

            self.last_heartbeat = time.monotonic()
            frame_count  += 1
            fps_counter  += 1
            if time.monotonic() - fps_ts >= 1.0:
                fps_display = fps_counter / (time.monotonic() - fps_ts)
                fps_counter = 0
                fps_ts      = time.monotonic()

            run_recog = (frame_count % cfg.RECOGNITION_EVERY_N_FRAMES == 0)

            # ── Detection ───────────────────────────────
            detections = []
            if self.caps["yolo"] and detector.is_available():
                with _yolo_lock:
                    detections = detector.detect_persons(
                        frame,
                        conf_threshold=cfg.YOLO_CONF,
                        imgsz=cfg.YOLO_IMGSZ,
                    )

            # ── Tracking ────────────────────────────────
            tracks = self._tracker.update(detections, frame)
            active_ids = {t["track_id"] for t in tracks}
            self._tracker.clear_stale(active_ids)

            # ── Recognition ─────────────────────────────
            if run_recog:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                for t in tracks:
                    self._process_track(t, frame, frame_rgb)

            # ── Draw ────────────────────────────────────
            for t in tracks:
                tid   = t["track_id"]
                state = self._track_states.get(tid, {})
                utils.draw_person(
                    frame,
                    t["x1"], t["y1"], t["x2"], t["y2"],
                    name=state.get("name", "Unknown"),
                    uid=state.get("uid"),
                    confidence=state.get("confidence", 0.0),
                    method=state.get("method", "none"),
                    track_id=tid if cfg.SHOW_TRACK_ID else None,
                    show_conf=cfg.SHOW_CONFIDENCE,
                )

            utils.draw_hud(frame, self.camera_index, len(tracks), fps_display)

            # ── Encode for MJPEG / Flask ─────────────────
            ret2, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
            if ret2:
                with self._frame_lock:
                    self.latest_frame    = buf.tobytes()
                    self.person_detected = len(tracks) > 0

            # Push event to shared queue (non-blocking)
            if tracks:
                event = {
                    "camera":  self.camera_index,
                    "persons": [
                        {
                            "track_id":   t["track_id"],
                            "uid":        self._track_states.get(t["track_id"], {}).get("uid"),
                            "name":       self._track_states.get(t["track_id"], {}).get("name", "Unknown"),
                            "confidence": self._track_states.get(t["track_id"], {}).get("confidence", 0.0),
                            "method":     self._track_states.get(t["track_id"], {}).get("method", "none"),
                        }
                        for t in tracks
                    ],
                }
                try:
                    result_queue.put_nowait(event)
                except queue.Full:
                    pass  # discard if queue is full

            # ── Display window ───────────────────────────
            cv2.imshow(f"{cfg.WINDOW_PREFIX} Camera {self.camera_index}", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                _stop_event.set()
                break

        cap.release()
        cv2.destroyWindow(f"{cfg.WINDOW_PREFIX} Camera {self.camera_index}")
        logger.info("Camera %d stopped.", self.camera_index)

    def _process_track(self, track: dict, frame: np.ndarray, frame_rgb: np.ndarray):
        tid = track["track_id"]
        if tid not in self._track_states:
            self._track_states[tid] = {
                "uid": None, "name": "Unknown", "confidence": 0.0,
                "method": "none", "unknown_frames": 0, "last_checked": 0.0,
            }
        state = self._track_states[tid]
        now   = time.monotonic()

        # Cache hit?
        if (state["uid"] is not None
                and state["confidence"] >= cfg.IDENTITY_CACHE_CONF_MIN
                and (now - state["last_checked"]) < cfg.IDENTITY_CACHE_TTL_S):
            return

        x1, y1, x2, y2 = track["x1"], track["y1"], track["x2"], track["y2"]
        crop_bgr = utils.crop_from_box(frame, x1, y1, x2, y2)
        if crop_bgr.size == 0:
            return

        # Face
        face_result = None
        if self.caps["face"] and face_module.is_available():
            face_results = face_module.recognize_faces(
                frame_rgb,
                tolerance=cfg.FACE_TOLERANCE,
                model=cfg.FACE_MODEL,
                scale=cfg.FACE_SCALE,
            )
            for fr in face_results:
                fx = (fr["left"] + fr["right"]) // 2
                fy = (fr["top"]  + fr["bottom"]) // 2
                if x1 <= fx <= x2 and y1 <= fy <= y2:
                    face_result = fr
                    break

        # ReID
        reid_result = None
        if self.caps["reid"] and reid_module.is_available():
            reid_result = reid_module.identify_person(
                crop_bgr, threshold=cfg.REID_THRESHOLD
            )

        decision = utils.decide_identity(
            face_result, reid_result,
            face_threshold=self._thresholds["face"],
            reid_threshold=self._thresholds["reid"],
        )

        state["uid"]          = decision["uid"]
        state["name"]         = decision["name"]
        state["confidence"]   = decision["confidence"]
        state["method"]       = decision["method"]
        state["last_checked"] = now

        if state["uid"] is None:
            state["unknown_frames"] = state.get("unknown_frames", 0) + 1
            if state["unknown_frames"] >= cfg.INTRUDER_FRAMES_THRESHOLD:
                utils.save_intruder(frame)
                state["unknown_frames"] = 0
        else:
            state["unknown_frames"] = 0

    def get_frame(self) -> Optional[bytes]:
        with self._frame_lock:
            return self.latest_frame

    def is_healthy(self, timeout_s: float = 10.0) -> bool:
        return (time.monotonic() - self.last_heartbeat) < timeout_s


# ─────────────────────────────────────────────
#  Watchdog thread
# ─────────────────────────────────────────────
def watchdog(workers: list[CameraWorker]):
    while not _stop_event.is_set():
        for w in workers:
            if not w.is_alive() or not w.is_healthy():
                logger.warning("Camera %d watchdog: restarting thread.", w.camera_index)
                # Note: full restart would require re-creating the thread
                # For now, just log the alert
        time.sleep(5.0)


# ─────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────
def start(camera_indices: list[int] = None) -> list[CameraWorker]:
    """
    Start all camera workers. Returns list of workers.
    Can be imported by app.py to expose MJPEG per camera.
    """
    if camera_indices is None:
        camera_indices = cfg.CAMERA_INDICES

    # Load models (shared across threads)
    caps = {"yolo": False, "face": False, "reid": False}
    caps["yolo"] = detector.load_model(cfg.YOLO_WEIGHTS, fp16=cfg.YOLO_FP16)

    if face_module.FACE_RECOGNITION_AVAILABLE:
        n = face_module.load_known_faces()
        caps["face"] = n > 0

    try:
        if reid_module.TORCHREID_AVAILABLE:
            ok = reid_module.load_model(cfg.REID_BACKBONE)
            if ok:
                n = reid_module.build_reference_db()
                caps["reid"] = n > 0
    except AttributeError:
        pass

    logger.info("Multi-camera starting. Capabilities: %s", caps)

    workers = []
    for idx in camera_indices:
        w = CameraWorker(idx, caps)
        w.start()
        workers.append(w)

    # Start watchdog
    threading.Thread(
        target=watchdog, args=(workers,), daemon=True, name="watchdog"
    ).start()

    return workers


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    workers = start()
    try:
        while not _stop_event.is_set():
            time.sleep(0.5)
    except KeyboardInterrupt:
        _stop_event.set()
    logger.info("Multi-camera stopped.")
