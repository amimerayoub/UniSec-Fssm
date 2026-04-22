"""
============================================================
  FSSM â€” Smart University Security System  v4.0
  â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
  New in v4:
   â€¢ Camera manager (detect/switch/RTSP)
   â€¢ Auto face-encoding on startup
   â€¢ Add-member flow (capture â†’ detect â†’ train)
   â€¢ Telegram alerts (intruder detection)
   â€¢ Unified /api/v1/* REST layer
   â€¢ SSE stream /api/v1/live
   â€¢ All v3 routes preserved
============================================================
"""

import os, json, shutil, base64, logging, threading, time, io
from logging.handlers import RotatingFileHandler
from datetime import datetime
from collections import defaultdict

import cv2
import numpy as np
from flask import (Flask, render_template, request, jsonify,
                   send_from_directory, Response, stream_with_context)
from ultralytics import YOLO

import database as db
import config as cfg
import utils as utils_v3
import camera_manager
import telegram_bot

# â”€â”€ v3 modules (graceful) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
v3_available = {"face": False, "reid": False, "multi_cam": False}

try:
    import face_module
    v3_available["face"] = True
except ImportError:
    face_module = None

try:
    import reid as reid_module
    v3_available["reid"] = True
except ImportError:
    reid_module = None

try:
    import multi_camera
    v3_available["multi_cam"] = True
except ImportError:
    multi_camera = None

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
#  Logging
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
os.makedirs(LOG_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        RotatingFileHandler(os.path.join(LOG_DIR, "unisec.log"),
                            maxBytes=5_000_000, backupCount=5, encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger("unisec")

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
#  App
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("FLASK_SECRET", "dev-secret-change-me")

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
STATIC_DIR = os.path.join(BASE_DIR, "static")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

db.init_db()

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
#  YOLOv8
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
logger.info("Loading YOLOv8nâ€¦")
_yolo_model = YOLO(cfg.YOLO_WEIGHTS)
logger.info("YOLOv8 ready.")

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
#  Face + ReID init (auto-train if needed)
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
_face_encodings_count = 0
_reid_refs_count      = 0

if v3_available["face"]:
    logger.info("Loading face encodings (auto-train if missing)â€¦")
    _face_encodings_count = face_module.load_known_faces()
    logger.info("Face module: %d encodings.", _face_encodings_count)

if v3_available["reid"]:
    try:
        ok = reid_module.load_model(cfg.REID_BACKBONE)
        if ok:
            _reid_refs_count = reid_module.build_reference_db()
    except Exception as e:
        logger.warning("ReID init failed: %s", e)
        v3_available["reid"] = False

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
#  Telegram
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
if cfg.TELEGRAM_BOT_TOKEN and cfg.TELEGRAM_CHAT_ID:
    telegram_bot.configure(cfg.TELEGRAM_BOT_TOKEN, cfg.TELEGRAM_CHAT_ID,
                           cfg.TELEGRAM_COOLDOWN_S)

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
#  Shared state
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
_lock              = threading.Lock()
person_detected    = False
latest_frame       = None
camera_active      = False

# Pre-register default camera
_default_source = str(cfg.CAMERA_INDEX)
_active_camera_id = None
if _default_source.startswith("http"):
    try:
        _active_camera_id = camera_manager.cam_manager.add_camera(_default_source, "Default IP Camera")
    except Exception as e:
        logger.error(f"Could not connect to default IP camera {_default_source} on startup: {e}")
        # We can fall back to '0' or just leave active_id as None.
        _active_camera_id = "0"
else:
    _active_camera_id = _default_source

if _active_camera_id is None:
    _active_camera_id = "0"

_recognition_state: dict = {}

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
#  Placeholder frame
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def _make_placeholder():
    img = np.zeros((360, 640, 3), dtype=np.uint8)
    cv2.putText(img, "Camera not available", (110, 170),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (60, 60, 60), 2)
    cv2.putText(img, "Select a camera from the dashboard", (90, 210),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (50, 50, 50), 1)
    _, buf = cv2.imencode(".jpg", img)
    return buf.tobytes()

PLACEHOLDER_FRAME = _make_placeholder()

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
#  Main camera worker (v4 â€” uses camera_manager)
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# ------------------------------------------------------------
# Main camera worker (v4.1 - FFMPEG forced + retry + hot-switch)
# ------------------------------------------------------------
def _resolve_active_camera_source(camera_id: str):
    return camera_id


def camera_worker_v4():
    global person_detected, latest_frame, camera_active

    try:
        from tracker import PersonTracker
        tracker = PersonTracker(max_age=cfg.DEEPSORT_MAX_AGE, min_hits=cfg.DEEPSORT_MIN_HITS)
    except Exception:
        tracker = None

    was_detected = False
    frame_count = 0
    track_states: dict = {}
    thresholds = cfg.THRESHOLDS[cfg.DEFAULT_THRESHOLD_PROFILE]

    # FPS tracking
    fps = 0.0
    fps_frame_count = 0
    fps_t0 = time.monotonic()

    logger.info("v4 camera worker started (CameraManager + VideoStream threaded).")

    # Ensure the default camera is started on boot
    if not camera_manager.cam_manager.active_stream:
        camera_manager.cam_manager.start_camera(_active_camera_id)

    while True:
        # Hot-switch: if active camera changed, start new one
        if camera_manager.cam_manager.active_id != _active_camera_id:
            camera_manager.cam_manager.start_camera(_active_camera_id)

        success, frame = camera_manager.cam_manager.get_active_raw_frame()
        if not success or frame is None:
            camera_active = False
            time.sleep(0.05)
            continue

        camera_active = True
        frame_count += 1

        # Real-time FPS calculation (rolling over 30 frames)
        fps_frame_count += 1
        if fps_frame_count >= 30:
            now = time.monotonic()
            fps = fps_frame_count / max(now - fps_t0, 0.001)
            fps_t0 = now
            fps_frame_count = 0
        run_recog = (frame_count % cfg.RECOGNITION_EVERY_N_FRAMES == 0)

        results = _yolo_model(frame, verbose=False)
        detections = []
        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                if _yolo_model.names[cls] != "person" or conf < cfg.YOLO_CONF:
                    continue
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                detections.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2, "confidence": conf})

        detected = len(detections) > 0

        if tracker:
            tracks = tracker.update(detections, frame)
        else:
            tracks = [{"track_id": i, **d, "uid": None, "name": None,
                       "confidence": d["confidence"], "method": "det"}
                      for i, d in enumerate(detections)]

        active_ids = {t["track_id"] for t in tracks}
        if tracker:
            tracker.clear_stale(active_ids)

        if run_recog and (v3_available["face"] or v3_available["reid"]):
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            for t in tracks:
                tid = t["track_id"]
                if tid not in track_states:
                    track_states[tid] = {
                        "uid": None,
                        "name": "Unknown",
                        "confidence": 0.0,
                        "method": "none",
                        "unknown_frames": 0,
                        "last_checked": 0.0,
                    }
                state = track_states[tid]
                now = time.monotonic()

                if (
                    state["uid"] is not None
                    and state["confidence"] >= cfg.IDENTITY_CACHE_CONF_MIN
                    and (now - state["last_checked"]) < cfg.IDENTITY_CACHE_TTL_S
                ):
                    continue

                x1, y1, x2, y2 = t["x1"], t["y1"], t["x2"], t["y2"]
                crop = utils_v3.crop_from_box(frame, x1, y1, x2, y2)
                if crop.size == 0:
                    continue

                face_result = None
                if v3_available["face"] and face_module.is_available():
                    for fr in face_module.recognize_faces(
                        frame_rgb,
                        tolerance=cfg.FACE_TOLERANCE,
                        model=cfg.FACE_MODEL,
                        scale=cfg.FACE_SCALE,
                    ):
                        fx = (fr["left"] + fr["right"]) // 2
                        fy = (fr["top"] + fr["bottom"]) // 2
                        if x1 <= fx <= x2 and y1 <= fy <= y2:
                            face_result = fr
                            break

                reid_result = None
                if v3_available["reid"] and reid_module.is_available():
                    reid_result = reid_module.identify_person(crop, threshold=cfg.REID_THRESHOLD)

                decision = utils_v3.decide_identity(
                    face_result,
                    reid_result,
                    face_threshold=thresholds["face"],
                    reid_threshold=thresholds["reid"],
                )
                state.update(
                    {
                        "uid": decision["uid"],
                        "name": decision["name"],
                        "confidence": decision["confidence"],
                        "method": decision["method"],
                        "last_checked": now,
                    }
                )

                if state["uid"] is None:
                    state["unknown_frames"] = state.get("unknown_frames", 0) + 1
                    if state["unknown_frames"] >= cfg.INTRUDER_FRAMES_THRESHOLD:
                        utils_v3.save_intruder(frame)
                        telegram_bot.send_intruder_alert(frame, location="main entrance")
                        state["unknown_frames"] = 0
                else:
                    state["unknown_frames"] = 0

        with _lock:
            _recognition_state.clear()
            for t in tracks:
                tid = t["track_id"]
                state = track_states.get(tid, {})
                _recognition_state[tid] = {
                    "uid": state.get("uid"),
                    "name": state.get("name", "Unknown"),
                    "confidence": state.get("confidence", 0.0),
                    "method": state.get("method", "none"),
                    "x1": t["x1"],
                    "y1": t["y1"],
                    "x2": t["x2"],
                    "y2": t["y2"],
                }
            person_detected = detected

        for t in tracks:
            tid = t["track_id"]
            state = track_states.get(tid, {})
            utils_v3.draw_person(
                frame,
                t["x1"],
                t["y1"],
                t["x2"],
                t["y2"],
                name=state.get("name", "Unknown"),
                uid=state.get("uid"),
                confidence=state.get("confidence", 0.0),
                method=state.get("method", "none"),
                track_id=tid,
                show_conf=cfg.SHOW_CONFIDENCE,
            )

        cam_label = _active_camera_id if _active_camera_id else "0"
        utils_v3.draw_hud(frame, camera_id=cam_label, person_count=len(tracks), fps=fps)

        if detected and not was_detected:
            cv2.imwrite(os.path.join(STATIC_DIR, "detected.jpg"), frame)
        was_detected = detected

        ret, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ret:
            with _lock:
                latest_frame = buf.tobytes()


# ------------------------------------------------------------
# MJPEG generators
# ------------------------------------------------------------
def generate_frames():
    while True:
        with _lock:
            fb = latest_frame
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + (fb or PLACEHOLDER_FRAME) + b"\r\n")
        time.sleep(0.033)


def generate_frames_for_camera(camera_id: str):
    cid = str(camera_id)
    while True:
        fb = None

        if cid in ("0", "main") or cid == str(_active_camera_id):
            with _lock:
                fb = latest_frame

        if fb is None:
            if cid in camera_manager.cam_manager.cameras:
                camera_manager.cam_manager.start_camera(cid)
                success, frame = camera_manager.cam_manager.get_active_raw_frame()
                if success:
                    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 78])
                    if ok:
                        fb = buf.tobytes()

        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + (fb or PLACEHOLDER_FRAME) + b"\r\n")
        time.sleep(0.033)


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
#  Helpers
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def get_student_images(uid: str) -> list:
    folder = os.path.join(ASSETS_DIR, str(uid))
    if not os.path.isdir(folder):
        return []
    return [f"/assets/{uid}/{f}" for f in sorted(os.listdir(folder))
            if os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS]


def save_intruder_snapshot(uid: str) -> str:
    snap_dir = os.path.join(STATIC_DIR, "intruder_snapshots")
    os.makedirs(snap_dir, exist_ok=True)
    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f"intruder_{uid}_{ts}.jpg"
    live = os.path.join(STATIC_DIR, "detected.jpg")
    if os.path.exists(live):
        shutil.copy(live, os.path.join(snap_dir, name))
    return name


def retrain_system():
    """Reload face + ReID after adding a new member."""
    global _face_encodings_count, _reid_refs_count
    if v3_available["face"]:
        _face_encodings_count = face_module.load_known_faces(force_reload=True)
        logger.info("Retrained faces: %d encodings.", _face_encodings_count)
    if v3_available["reid"] and reid_module.is_available():
        _reid_refs_count = reid_module.build_reference_db()
        logger.info("Retrained ReID: %d UIDs.", _reid_refs_count)


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
#  Static
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
@app.route("/assets/<path:filepath>")
def serve_asset(filepath):
    return send_from_directory(ASSETS_DIR, filepath)


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
#  LEGACY ROUTES
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
@app.route("/")
def dashboard():
    return render_template("index.html")

@app.route("/video")
def video():
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/video/<camera_id>")
def video_camera(camera_id: str):
    return Response(generate_frames_for_camera(camera_id),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/video_feed/<camera_id>")
def video_feed(camera_id: str):
    return Response(generate_frames_for_camera(camera_id),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/detection_status")
def detection_status():
    with _lock:
        detected = person_detected
        active   = camera_active
        recog    = dict(_recognition_state)
    if not active:
        detected = True
    return jsonify({
        "person_detected":    detected,
        "camera_active":      active,
        "manual_mode":        not active,
        "recognized_persons": [
            {"uid": v["uid"], "name": v["name"],
             "confidence": v["confidence"], "method": v["method"]}
            for v in recog.values() if v.get("uid") is not None
        ],
    })

@app.route("/scan", methods=["POST"])
def scan():
    body      = request.get_json(force=True) or {}
    uid       = str(body.get("uid", "")).strip()
    zone_id   = body.get("zone", "main_entrance")
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    client_ip = request.remote_addr or "unknown"

    if db.is_brute_force(client_ip):
        db.log_access(uid or "N/A", status="blocked", terminal_ip=client_ip,
                      zone_id=zone_id, detection="brute_force")
        return jsonify({"status": "blocked",
                        "message": "Too many failed attempts. Terminal temporarily blocked.",
                        "timestamp": timestamp}), 429

    with _lock:
        detected = person_detected
        active   = camera_active

    if active and not detected:
        db.log_access(uid or "N/A", status="no_detection",
                      terminal_ip=client_ip, zone_id=zone_id, detection="none")
        return jsonify({"status": "no_detection",
                        "message": "No person detected. Please stand in front of the camera.",
                        "timestamp": timestamp})

    if not uid:
        return jsonify({"error": "UID is required."}), 400

    student = db.find_student_by_uid(uid)
    if not student:
        snap = save_intruder_snapshot(uid)
        db.record_failed_attempt(client_ip, uid)
        db.log_access(uid, status="denied", terminal_ip=client_ip,
                      zone_id=zone_id, snapshot=snap)
        return jsonify({"status": "denied",
                        "message": "Access Denied â€” Unauthorized UID",
                        "uid": uid,
                        "snapshot": f"/static/intruder_snapshots/{snap}",
                        "timestamp": timestamp})

    if student["status"] == "revoked":
        db.record_failed_attempt(client_ip, uid)
        db.log_access(uid, name=student["name"], status="denied",
                      terminal_ip=client_ip, zone_id=zone_id, detection="revoked_card")
        return jsonify({"status": "denied",
                        "message": f"Access Denied â€” Card revoked ({student.get('revoked_reason','N/A')})",
                        "uid": uid, "name": student["name"], "timestamp": timestamp})

    if student["status"] == "suspended":
        db.log_access(uid, name=student["name"], status="denied",
                      terminal_ip=client_ip, zone_id=zone_id, detection="suspended")
        return jsonify({"status": "denied", "message": "Access Denied â€” Account suspended",
                        "uid": uid, "name": student["name"], "timestamp": timestamp})

    if student.get("access_expires"):
        try:
            if datetime.now() > datetime.strptime(student["access_expires"], "%Y-%m-%d"):
                db.log_access(uid, name=student["name"], status="denied",
                              terminal_ip=client_ip, zone_id=zone_id, detection="expired")
                return jsonify({"status": "denied", "message": "Access Denied â€” Card expired",
                                "uid": uid, "name": student["name"], "timestamp": timestamp})
        except ValueError:
            pass

    schedule_check = db.check_access_schedule(student.get("role", "student"))
    if not schedule_check["allowed"]:
        db.log_access(uid, name=student["name"], status="outside_hours",
                      terminal_ip=client_ip, zone_id=zone_id, detection="schedule_violation")
        return jsonify({"status": "outside_hours",
                        "message": f"Access Denied â€” {schedule_check['reason']}",
                        "uid": uid, "name": student["name"], "timestamp": timestamp})

    with _lock:
        recog = dict(_recognition_state)
    recognition_match = next((v for v in recog.values() if v.get("uid") == uid), None)

    images = get_student_images(uid)
    db.log_access(uid, name=student["name"], status="granted",
                  terminal_ip=client_ip, zone_id=zone_id)
    logger.info("ACCESS GRANTED: uid=%s name=%s zone=%s", uid, student["name"], zone_id)

    return jsonify({
        "status":    "granted",
        "name":      student["name"],
        "uid":       uid,
        "major":     student.get("major", "N/A"),
        "year":      student.get("year", "N/A"),
        "role":      student.get("role", "student"),
        "images":    images,
        "timestamp": timestamp,
        "recognition": {
            "face_confidence": recognition_match.get("confidence") if recognition_match else None,
            "method":          recognition_match.get("method", "nfc_only") if recognition_match else "nfc_only",
            "auto_identified": recognition_match is not None,
        },
    })

@app.route("/students")
def students_list():
    return jsonify({"students": db.get_all_students()})

@app.route("/images/<uid>")
def images(uid):
    student = db.find_student_by_uid(uid)
    if not student:
        return jsonify({"error": "Student not found"}), 404
    return jsonify({"uid": uid, "name": student["name"],
                    "images": get_student_images(uid)})

@app.route("/logs")
def logs():
    return jsonify({"logs": db.get_access_logs(50)})

@app.route("/upload", methods=["POST"])
def upload():
    body = request.get_json(force=True) or {}
    b64  = body.get("image", "")
    if not b64:
        return jsonify({"error": "No image data"}), 400
    if "," in b64:
        b64 = b64.split(",", 1)[1]
    try:
        img_bytes = base64.b64decode(b64)
    except Exception as e:
        return jsonify({"error": f"Invalid base64: {e}"}), 400
    captures_dir = os.path.join(STATIC_DIR, "captures")
    os.makedirs(captures_dir, exist_ok=True)
    ts       = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    filename = f"capture_{ts}.jpg"
    with open(os.path.join(captures_dir, filename), "wb") as f:
        f.write(img_bytes)
    return jsonify({"status": "success", "filename": filename,
                    "url": f"/static/captures/{filename}",
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")})


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
#  API v1
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

@app.route("/api/v1/status")
def api_status():
    with _lock:
        detected = person_detected
        active   = camera_active
    stats = db.get_stats()
    return jsonify({
        "system":   "online",
        "camera":   {"active": active, "person_detected": detected},
        "manual_mode": not active,
        "stats":    stats,
        "version":  "4.0",
        "capabilities": {
            "face_recognition": v3_available["face"],
            "reid":             v3_available["reid"],
            "multi_camera":     v3_available["multi_cam"],
            "face_encodings":   _face_encodings_count,
            "reid_references":  _reid_refs_count,
        },
    })

@app.route("/api/v1/live")
def api_live_stream():
    def event_generator():
        while True:
            with _lock:
                recog = dict(_recognition_state)
            data = {
                "timestamp": datetime.now().isoformat(),
                "persons": [{"track_id": tid, **info} for tid, info in recog.items()],
            }
            yield f"data: {json.dumps(data)}\n\n"
            time.sleep(0.5)
    return Response(stream_with_context(event_generator()), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# â”€â”€ Camera management â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
@app.route("/api/cameras", methods=["GET"])
@app.route("/api/v1/cameras", methods=["GET"])
def api_list_cameras():
    cameras = camera_manager.cam_manager.list_cameras()
    return jsonify({"cameras": cameras, "active": _active_camera_id})


@app.route("/api/cameras/detect", methods=["POST"])
@app.route("/api/v1/cameras/detect", methods=["POST"])
def api_detect_cameras():
    camera_manager.cam_manager._detect_usb_cameras()
    return jsonify({"cameras": camera_manager.cam_manager.list_cameras()})


@app.route("/api/cameras/switch", methods=["POST"])
@app.route("/api/v1/cameras/switch", methods=["POST"])
def api_switch_camera():
    global _active_camera_id
    body = request.get_json(force=True) or {}
    cam_id = str(body.get("camera_id", "0")).strip()

    if not camera_manager.cam_manager.start_camera(cam_id):
        logger.error("Camera switch failed (unreachable or invalid source): %s", cam_id)
        return jsonify({"error": f"Camera not reachable or invalid: {cam_id}"}), 400

    _active_camera_id = cam_id
    logger.info("Camera switched to id=%s", cam_id)
    return jsonify({"status": "switched", "camera_id": cam_id})


@app.route("/api/cameras/add", methods=["POST"])
@app.route("/api/v1/cameras/rtsp", methods=["POST"])
def api_add_rtsp():
    body  = request.get_json(force=True) or {}
    url   = body.get("url", "").strip()
    label = body.get("label", "IP Camera")
    if not url:
        return jsonify({"error": "url is required"}), 400
    try:
        sid = camera_manager.cam_manager.add_camera(url, label)
    except ValueError as e:
        logger.error("Camera registration failed: %s", e)
        return jsonify({"error": str(e)}), 400
    
    return jsonify({"status": "registered", "camera_id": sid, "source": url})


# â”€â”€ Add member â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
@app.route("/api/v1/members/capture", methods=["POST"])
def api_capture_member():
    """
    Save a base64 image frame to assets/<uid>/.
    Called repeatedly during the capture flow.
    """
    body = request.get_json(force=True) or {}
    uid  = str(body.get("uid", "")).strip()
    b64  = body.get("image", "")

    if not uid or not b64:
        return jsonify({"error": "uid and image required"}), 400
    if "," in b64:
        b64 = b64.split(",", 1)[1]

    try:
        img_bytes = base64.b64decode(b64)
    except Exception as e:
        return jsonify({"error": f"Invalid base64: {e}"}), 400

    uid_dir = os.path.join(ASSETS_DIR, uid)
    os.makedirs(uid_dir, exist_ok=True)

    # Detect face before saving
    img_arr = np.frombuffer(img_bytes, np.uint8)
    frame   = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)

    face_detected = False
    if v3_available["face"] and face_module.FACE_RECOGNITION_AVAILABLE:
        import face_recognition as fr_lib
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        locations = fr_lib.face_locations(rgb, model="hog")
        face_detected = len(locations) > 0

    if not face_detected:
        return jsonify({"status": "no_face", "message": "No face detected in frame â€” skipped."})

    ts       = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    filename = f"capture_{ts}.jpg"
    filepath = os.path.join(uid_dir, filename)
    with open(filepath, "wb") as f:
        f.write(img_bytes)

    count = len([f for f in os.listdir(uid_dir)
                 if os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS])

    return jsonify({"status": "saved", "filename": filename,
                    "face_detected": True, "total_captures": count})


@app.route("/api/v1/members", methods=["POST"])
def api_add_member():
    """
    Finalize adding a new member: register in DB + retrain.
    """
    body  = request.get_json(force=True) or {}
    uid   = str(body.get("uid", "")).strip()
    name  = body.get("name", "").strip()
    major = body.get("major", "N/A")
    year  = body.get("year", "N/A")
    role  = body.get("role", "student")

    if not uid or not name:
        return jsonify({"error": "uid and name are required"}), 400

    # Check capture count
    uid_dir = os.path.join(ASSETS_DIR, uid)
    captures = len([f for f in os.listdir(uid_dir)
                    if os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS]) \
               if os.path.isdir(uid_dir) else 0

    if captures == 0:
        return jsonify({"error": "No face captures found. Please capture images first."}), 400

    # Add to DB (or update)
    existing = db.find_student_by_uid(uid)
    if existing:
        db.update_student(uid, name=name, major=major, year=year, role=role)
    else:
        db.add_student(uid=uid, name=name, major=major, year=year, role=role)

    # Retrain asynchronously
    threading.Thread(target=retrain_system, daemon=True, name="retrain").start()

    logger.info("New member added: uid=%s name=%s (%d captures)", uid, name, captures)
    return jsonify({"status": "created", "uid": uid, "name": name,
                    "captures": captures, "training": "started"})


# â”€â”€ Training â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
@app.route("/api/v1/train", methods=["POST"])
def api_train():
    threading.Thread(target=retrain_system, daemon=True, name="retrain").start()
    return jsonify({"status": "training_started"})


@app.route("/api/v1/faces/reload", methods=["POST"])
def api_reload_faces():
    if not v3_available["face"]:
        return jsonify({"error": "face_recognition not available"}), 503
    n = face_module.load_known_faces(force_reload=True)
    global _face_encodings_count
    _face_encodings_count = n
    return jsonify({"status": "reloaded", "encodings": n})


# â”€â”€ Telegram â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
@app.route("/api/v1/telegram/configure", methods=["POST"])
def api_telegram_configure():
    body     = request.get_json(force=True) or {}
    token    = body.get("token", "").strip()
    chat_id  = body.get("chat_id", "").strip()
    cooldown = float(body.get("cooldown", 30))
    if not token or not chat_id:
        return jsonify({"error": "token and chat_id required"}), 400
    telegram_bot.configure(token, chat_id, cooldown)
    return jsonify({"status": "configured"})


@app.route("/api/v1/telegram/test", methods=["POST"])
def api_telegram_test():
    result = telegram_bot.test_connection()
    return jsonify(result)


@app.route("/api/v1/telegram/status", methods=["GET"])
def api_telegram_status():
    return jsonify({
        "configured": telegram_bot.is_configured(),
        "token_set":  bool(telegram_bot.BOT_TOKEN),
        "chat_id_set": bool(telegram_bot.CHAT_ID),
    })


# â”€â”€ Recognition â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
@app.route("/api/v1/recognition/status")
def api_recognition_status():
    return jsonify({
        "face_recognition": {
            "available":        v3_available["face"],
            "encodings_loaded": _face_encodings_count,
            "model":            cfg.FACE_MODEL,
            "tolerance":        cfg.FACE_TOLERANCE,
        },
        "reid": {
            "available":           v3_available["reid"],
            "references_indexed":  _reid_refs_count,
            "backbone":            cfg.REID_BACKBONE,
            "threshold":           cfg.REID_THRESHOLD,
        },
        "deepsort": {"available": True, "max_age": cfg.DEEPSORT_MAX_AGE},
        "cameras":  [{"id": "0", "healthy": camera_active, "thread": "main"}],
    })


@app.route("/api/v1/recognize", methods=["POST"])
def api_recognize_image():
    body = request.get_json(force=True) or {}
    b64  = body.get("image", "")
    if not b64:
        return jsonify({"error": "No image"}), 400
    if "," in b64:
        b64 = b64.split(",", 1)[1]
    try:
        img_bytes = base64.b64decode(b64)
        img_arr   = np.frombuffer(img_bytes, np.uint8)
        frame_bgr = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
        if frame_bgr is None:
            raise ValueError("Invalid image")
    except Exception as e:
        return jsonify({"error": str(e)}), 400

    frame_rgb  = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    thresholds = cfg.THRESHOLDS[cfg.DEFAULT_THRESHOLD_PROFILE]
    results    = []

    face_results = []
    if v3_available["face"] and face_module.is_available():
        face_results = face_module.recognize_faces(frame_rgb, tolerance=cfg.FACE_TOLERANCE,
                                                   model=cfg.FACE_MODEL)
    reid_result = None
    if v3_available["reid"] and reid_module.is_available():
        reid_result = reid_module.identify_person(frame_bgr, threshold=cfg.REID_THRESHOLD)

    for fr in face_results:
        decision = utils_v3.decide_identity(fr, reid_result,
                                            face_threshold=thresholds["face"],
                                            reid_threshold=thresholds["reid"])
        results.append({"face_box": {"top": fr["top"], "right": fr["right"],
                                     "bottom": fr["bottom"], "left": fr["left"]},
                        "decision": decision})

    if not face_results and reid_result:
        results.append({"face_box": None,
                        "decision": utils_v3.decide_identity(None, reid_result,
                                                             face_threshold=thresholds["face"],
                                                             reid_threshold=thresholds["reid"])})
    return jsonify({"results": results, "face_count": len(face_results),
                    "timestamp": datetime.now().isoformat()})


# â”€â”€ Students CRUD â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
@app.route("/api/v1/students", methods=["GET"])
def api_list_students():
    return jsonify({"students": db.get_all_students()})

@app.route("/api/v1/students/<uid>", methods=["GET"])
def api_get_student(uid):
    student = db.find_student_by_uid(uid)
    if not student:
        return jsonify({"error": "Not found"}), 404
    student["images"]  = get_student_images(uid)
    student["history"] = db.get_student_access_history(uid, limit=10)
    return jsonify(student)

@app.route("/api/v1/students", methods=["POST"])
def api_add_student():
    body = request.get_json(force=True) or {}
    uid  = str(body.get("uid", "")).strip()
    name = body.get("name", "").strip()
    if not uid or not name:
        return jsonify({"error": "uid and name required"}), 400
    if db.find_student_by_uid(uid):
        return jsonify({"error": "UID already exists"}), 409
    sid = db.add_student(uid=uid, name=name, major=body.get("major", "N/A"),
                         year=body.get("year", "N/A"), role=body.get("role", "student"),
                         zones=body.get("zones", ["main_entrance"]))
    return jsonify({"status": "created", "id": sid, "uid": uid}), 201

@app.route("/api/v1/students/<uid>", methods=["PATCH"])
def api_update_student(uid):
    body = request.get_json(force=True) or {}
    if db.update_student(uid, **body):
        return jsonify({"status": "updated", "uid": uid})
    return jsonify({"error": "Not found"}), 404

@app.route("/api/v1/students/<uid>", methods=["DELETE"])
def api_delete_student(uid):
    if db.delete_student(uid):
        return jsonify({"status": "deleted", "uid": uid})
    return jsonify({"error": "Not found"}), 404

@app.route("/api/v1/students/<uid>/revoke", methods=["POST"])
def api_revoke_card(uid):
    body   = request.get_json(force=True) or {}
    reason = body.get("reason", "Card lost or stolen")
    if db.revoke_student(uid, reason):
        return jsonify({"status": "revoked", "uid": uid, "reason": reason})
    return jsonify({"error": "Not found"}), 404

@app.route("/api/v1/students/<uid>/reactivate", methods=["POST"])
def api_reactivate_card(uid):
    if db.reactivate_student(uid):
        return jsonify({"status": "reactivated", "uid": uid})
    return jsonify({"error": "Not found"}), 404

@app.route("/api/v1/logs", methods=["GET"])
def api_logs():
    limit = request.args.get("limit", 50, type=int)
    return jsonify({"logs": db.get_access_logs(min(limit, 500))})

@app.route("/api/v1/logs/export", methods=["GET"])
def api_export_logs():
    import csv, io as _io
    logs = db.get_access_logs(limit=10000)
    if not logs:
        return jsonify({"error": "No logs"}), 404
    output = _io.StringIO()
    writer = csv.DictWriter(output, fieldnames=logs[0].keys())
    writer.writeheader()
    writer.writerows(logs)
    return Response(output.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=logs.csv"})

@app.route("/api/v1/stats", methods=["GET"])
def api_stats():
    return jsonify(db.get_stats())


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
#  Entry Point
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
if __name__ == "__main__":
    for d in [ASSETS_DIR,
              os.path.join(STATIC_DIR, "intruder_snapshots"),
              os.path.join(STATIC_DIR, "captures"),
              cfg.INTRUDERS_DIR]:
        os.makedirs(d, exist_ok=True)

    t = threading.Thread(target=camera_worker_v4, daemon=True, name="camera-v4")
    t.start()

    logger.info("=" * 60)
    logger.info("  FSSM â€” Smart University Security System  v4.0")
    logger.info("  Face recognition : %s (%d encodings)",
                "âœ“" if v3_available["face"] else "âœ—", _face_encodings_count)
    logger.info("  ReID             : %s (%d UIDs)",
                "âœ“" if v3_available["reid"] else "âœ—", _reid_refs_count)
    logger.info("  Telegram         : %s", "âœ“" if telegram_bot.is_configured() else "âœ— (not configured)")
    logger.info("  Dashboard        : http://127.0.0.1:5000")
    logger.info("=" * 60)

    app.run(debug=False, host="0.0.0.0", port=5000, use_reloader=False)
