"""
============================================================
  FSSM — Smart University Security System  v3.0
  ────────────────────────────────────────────────────────
  Upgrades over v2.0:
   • Real-time facial recognition (face_recognition/dlib)
   • Multi-camera support with DeepSORT tracking
   • Re-identification by appearance (TorchReID)
   • Graceful degradation: each module optional
   • /api/v1/live — SSE stream of recognition events
   • /video/<camera_id> — per-camera MJPEG feeds
   • /api/v1/faces/reload — hot-reload face encodings
   • /api/v1/recognition/status — capabilities report
   • All v2.0 routes preserved
============================================================
"""

import os
import json
import shutil
import base64
import logging
import threading
import time
from logging.handlers import RotatingFileHandler
from datetime import datetime
from collections import defaultdict

import cv2
import numpy as np
from flask import (Flask, render_template, request, jsonify,
                   send_from_directory, Response, stream_with_context)
from ultralytics import YOLO

# ── Local modules ──────────────────────────────────────────
import database as db

# ── v3.0 modules (graceful import) ────────────────────────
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

import config as cfg
import utils as utils_v3


# ─────────────────────────────────────────────
#  Structured Logging
# ─────────────────────────────────────────────
LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
os.makedirs(LOG_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        RotatingFileHandler(
            os.path.join(LOG_DIR, "unisec.log"),
            maxBytes=5_000_000,
            backupCount=5,
            encoding="utf-8",
        ),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger("unisec")


# ─────────────────────────────────────────────
#  App & Path Configuration
# ─────────────────────────────────────────────
app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("FLASK_SECRET", "dev-secret-change-me")

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
STATIC_DIR = os.path.join(BASE_DIR, "static")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


# ─────────────────────────────────────────────
#  Initialize Database
# ─────────────────────────────────────────────
db.init_db()


# ─────────────────────────────────────────────
#  Load YOLOv8 (legacy single-camera thread)
# ─────────────────────────────────────────────
logger.info("Loading YOLOv8n model...")
_yolo_model = YOLO(cfg.YOLO_WEIGHTS)
logger.info("YOLOv8 ready.")


# ─────────────────────────────────────────────
#  v3.0 — Initialize Face + ReID modules
# ─────────────────────────────────────────────
_face_encodings_count = 0
_reid_refs_count      = 0

if v3_available["face"]:
    logger.info("Loading face recognition encodings...")
    _face_encodings_count = face_module.load_known_faces()
    logger.info("Face module: %d encodings loaded.", _face_encodings_count)

if v3_available["reid"]:
    logger.info("Loading ReID model (%s)...", cfg.REID_BACKBONE)
    try:
        ok = reid_module.load_model(cfg.REID_BACKBONE)
        if ok:
            _reid_refs_count = reid_module.build_reference_db()
            logger.info("ReID module: %d UIDs indexed.", _reid_refs_count)
    except Exception as e:
        logger.warning("ReID init failed: %s", e)
        v3_available["reid"] = False


# ─────────────────────────────────────────────
#  Multi-camera workers (v3.0)
# ─────────────────────────────────────────────
_camera_workers: list = []

if v3_available["multi_cam"] and len(cfg.CAMERA_INDICES) > 1:
    logger.info("Starting multi-camera workers: %s", cfg.CAMERA_INDICES)
    _camera_workers = multi_camera.start(cfg.CAMERA_INDICES)
else:
    logger.info("Single-camera mode (legacy).")


# ─────────────────────────────────────────────
#  Shared Camera State (legacy single-cam)
# ─────────────────────────────────────────────
_lock              = threading.Lock()
person_detected    = False
latest_frame       = None
camera_active      = False

# v3.0 recognition state on main camera
_recognition_state: dict = {}   # track_id → {uid, name, confidence, method}


# ─────────────────────────────────────────────
#  v3.0 Camera Worker (upgraded single-cam)
# ─────────────────────────────────────────────
def camera_worker_v3():
    """
    Upgraded camera thread: YOLO + DeepSORT + Face + ReID.
    Falls back gracefully if v3 modules are unavailable.
    """
    global person_detected, latest_frame, camera_active

    # Local tracker
    try:
        from tracker import PersonTracker
        tracker = PersonTracker(
            max_age=cfg.DEEPSORT_MAX_AGE,
            min_hits=cfg.DEEPSORT_MIN_HITS,
        )
    except Exception:
        tracker = None

    cap = cv2.VideoCapture(cfg.CAMERA_INDEX)
    if not cap.isOpened():
        logger.warning("Webcam not found — camera feed will show placeholder.")
        camera_active = False
        return

    camera_active = True
    was_detected  = False
    frame_count   = 0

    # Per-track state
    track_states: dict[int, dict] = {}
    thresholds = cfg.THRESHOLDS[cfg.DEFAULT_THRESHOLD_PROFILE]

    logger.info("v3.0 camera worker started on index %d.", cfg.CAMERA_INDEX)

    while True:
        success, frame = cap.read()
        if not success:
            time.sleep(0.05)
            continue

        frame_count  += 1
        run_recog     = (frame_count % cfg.RECOGNITION_EVERY_N_FRAMES == 0)

        # ── YOLO detection ────────────────────────────────
        results   = _yolo_model(frame, verbose=False)
        detections = []

        for r in results:
            for box in r.boxes:
                cls  = int(box.cls[0])
                conf = float(box.conf[0])
                if _yolo_model.names[cls] != "person" or conf < cfg.YOLO_CONF:
                    continue
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                detections.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2,
                                    "confidence": conf})

        detected = len(detections) > 0

        # ── Tracking ──────────────────────────────────────
        if tracker:
            tracks = tracker.update(detections, frame)
        else:
            tracks = [{"track_id": i, **d, "uid": None, "name": None,
                       "confidence": d["confidence"], "method": "det"}
                      for i, d in enumerate(detections)]

        active_ids = {t["track_id"] for t in tracks}
        if tracker:
            tracker.clear_stale(active_ids)

        # ── v3.0 Recognition ──────────────────────────────
        if run_recog and (v3_available["face"] or v3_available["reid"]):
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            for t in tracks:
                tid = t["track_id"]
                if tid not in track_states:
                    track_states[tid] = {
                        "uid": None, "name": "Unknown",
                        "confidence": 0.0, "method": "none",
                        "unknown_frames": 0, "last_checked": 0.0,
                    }
                state = track_states[tid]
                now   = time.monotonic()

                # Cache hit?
                if (state["uid"] is not None
                        and state["confidence"] >= cfg.IDENTITY_CACHE_CONF_MIN
                        and (now - state["last_checked"]) < cfg.IDENTITY_CACHE_TTL_S):
                    continue

                x1, y1, x2, y2 = t["x1"], t["y1"], t["x2"], t["y2"]
                crop = utils_v3.crop_from_box(frame, x1, y1, x2, y2)
                if crop.size == 0:
                    continue

                # Face
                face_result = None
                if v3_available["face"] and face_module.is_available():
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
                if v3_available["reid"] and reid_module.is_available():
                    reid_result = reid_module.identify_person(
                        crop, threshold=cfg.REID_THRESHOLD
                    )

                decision = utils_v3.decide_identity(
                    face_result, reid_result,
                    face_threshold=thresholds["face"],
                    reid_threshold=thresholds["reid"],
                )

                state.update({
                    "uid":          decision["uid"],
                    "name":         decision["name"],
                    "confidence":   decision["confidence"],
                    "method":       decision["method"],
                    "last_checked": now,
                })

                if state["uid"] is None:
                    state["unknown_frames"] = state.get("unknown_frames", 0) + 1
                    if state["unknown_frames"] >= cfg.INTRUDER_FRAMES_THRESHOLD:
                        utils_v3.save_intruder(frame)
                        state["unknown_frames"] = 0
                else:
                    state["unknown_frames"] = 0

        # ── Update global recognition state ───────────────
        with _lock:
            _recognition_state.clear()
            for t in tracks:
                tid = t["track_id"]
                state = track_states.get(tid, {})
                _recognition_state[tid] = {
                    "uid":        state.get("uid"),
                    "name":       state.get("name", "Unknown"),
                    "confidence": state.get("confidence", 0.0),
                    "method":     state.get("method", "none"),
                    "x1": t["x1"], "y1": t["y1"],
                    "x2": t["x2"], "y2": t["y2"],
                }
            person_detected = detected

        # ── Draw ──────────────────────────────────────────
        for t in tracks:
            tid   = t["track_id"]
            state = track_states.get(tid, {})
            utils_v3.draw_person(
                frame,
                t["x1"], t["y1"], t["x2"], t["y2"],
                name=state.get("name", "Unknown"),
                uid=state.get("uid"),
                confidence=state.get("confidence", 0.0),
                method=state.get("method", "none"),
                track_id=tid,
                show_conf=cfg.SHOW_CONFIDENCE,
            )

        utils_v3.draw_hud(frame, camera_id=0, person_count=len(tracks))

        # ── Snapshot on first detection ────────────────────
        if detected and not was_detected:
            snap_path = os.path.join(STATIC_DIR, "detected.jpg")
            cv2.imwrite(snap_path, frame)
        was_detected = detected

        # ── Encode MJPEG ──────────────────────────────────
        ret, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ret:
            with _lock:
                latest_frame = buf.tobytes()

    cap.release()


# ── Placeholder frame ────────────────────────────────────
def _make_placeholder():
    img = np.zeros((360, 640, 3), dtype=np.uint8)
    cv2.putText(img, "Camera not available", (110, 170),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (60, 60, 60), 2, cv2.LINE_AA)
    cv2.putText(img, "Check webcam connection", (130, 210),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (50, 50, 50), 1, cv2.LINE_AA)
    _, buf = cv2.imencode('.jpg', img)
    return buf.tobytes()

PLACEHOLDER_FRAME = _make_placeholder()


# ─────────────────────────────────────────────
#  MJPEG Generators
# ─────────────────────────────────────────────
def generate_frames():
    """Main camera (camera 0)."""
    while True:
        with _lock:
            frame_bytes = latest_frame
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n'
               + (frame_bytes or PLACEHOLDER_FRAME) + b'\r\n')
        time.sleep(0.033)


def generate_frames_for_camera(camera_id: int):
    """Per-camera MJPEG for multi-camera mode."""
    if camera_id == 0 and not _camera_workers:
        yield from generate_frames()
        return

    worker = next((w for w in _camera_workers if w.camera_index == camera_id), None)
    while True:
        frame_bytes = worker.get_frame() if worker else None
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n'
               + (frame_bytes or PLACEHOLDER_FRAME) + b'\r\n')
        time.sleep(0.033)


# ─────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────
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
    path = os.path.join(snap_dir, name)
    live = os.path.join(STATIC_DIR, "detected.jpg")
    if os.path.exists(live):
        shutil.copy(live, path)
    return name


# ─────────────────────────────────────────────
#  Static serving
# ─────────────────────────────────────────────
@app.route("/assets/<path:filepath>")
def serve_asset(filepath):
    return send_from_directory(ASSETS_DIR, filepath)


# ═══════════════════════════════════════════════
#  LEGACY ROUTES (v2.0 backward compat)
# ═══════════════════════════════════════════════

@app.route("/")
def dashboard():
    return render_template("index.html")

@app.route("/video")
def video():
    return Response(generate_frames(),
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
            for v in recog.values()
            if v.get("uid") is not None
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
                        "message": "Access Denied — Unauthorized UID",
                        "uid": uid,
                        "snapshot": f"/static/intruder_snapshots/{snap}",
                        "timestamp": timestamp})

    if student["status"] == "revoked":
        db.record_failed_attempt(client_ip, uid)
        db.log_access(uid, name=student["name"], status="denied",
                      terminal_ip=client_ip, zone_id=zone_id, detection="revoked_card")
        return jsonify({"status": "denied",
                        "message": f"Access Denied — Card revoked ({student.get('revoked_reason','N/A')})",
                        "uid": uid, "name": student["name"], "timestamp": timestamp})

    if student["status"] == "suspended":
        db.log_access(uid, name=student["name"], status="denied",
                      terminal_ip=client_ip, zone_id=zone_id, detection="suspended")
        return jsonify({"status": "denied", "message": "Access Denied — Account suspended",
                        "uid": uid, "name": student["name"], "timestamp": timestamp})

    if student.get("access_expires"):
        try:
            if datetime.now() > datetime.strptime(student["access_expires"], "%Y-%m-%d"):
                db.log_access(uid, name=student["name"], status="denied",
                              terminal_ip=client_ip, zone_id=zone_id, detection="expired")
                return jsonify({"status": "denied", "message": "Access Denied — Card expired",
                                "uid": uid, "name": student["name"], "timestamp": timestamp})
        except ValueError:
            pass

    schedule_check = db.check_access_schedule(student.get("role", "student"))
    if not schedule_check["allowed"]:
        db.log_access(uid, name=student["name"], status="outside_hours",
                      terminal_ip=client_ip, zone_id=zone_id, detection="schedule_violation")
        return jsonify({"status": "outside_hours",
                        "message": f"Access Denied — {schedule_check['reason']}",
                        "uid": uid, "name": student["name"], "timestamp": timestamp})

    # ── v3.0: attach recognition info to granted response ──
    with _lock:
        recog = dict(_recognition_state)
    recognition_match = next(
        (v for v in recog.values() if v.get("uid") == uid), None
    )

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
        # v3 enrichment
        "recognition": {
            "face_confidence":  recognition_match.get("confidence", 0.0) if recognition_match else None,
            "method":           recognition_match.get("method", "nfc_only") if recognition_match else "nfc_only",
            "auto_identified":  recognition_match is not None,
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


# ─────────────────────────────────────────────
#  Browser Camera Upload
# ─────────────────────────────────────────────
@app.route("/upload", methods=["POST"])
def upload():
    body = request.get_json(force=True) or {}
    b64  = body.get("image", "")
    if not b64:
        return jsonify({"error": "No image data received"}), 400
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
    filepath = os.path.join(captures_dir, filename)
    with open(filepath, "wb") as f:
        f.write(img_bytes)
    return jsonify({"status": "success", "filename": filename,
                    "url": f"/static/captures/{filename}",
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")})


# ═══════════════════════════════════════════════
#  API v1 — All v2.0 routes + v3.0 additions
# ═══════════════════════════════════════════════

@app.route("/api/v1/status")
def api_status():
    with _lock:
        detected = person_detected
        active   = camera_active
    stats = db.get_stats()
    return jsonify({
        "system":  "online",
        "camera":  {"active": active, "person_detected": detected},
        "manual_mode": not active,
        "stats":   stats,
        "version": "3.0",
        "capabilities": {
            "face_recognition": v3_available["face"],
            "reid":             v3_available["reid"],
            "multi_camera":     v3_available["multi_cam"],
            "face_encodings":   _face_encodings_count,
            "reid_references":  _reid_refs_count,
            "cameras_active":   len(_camera_workers) or 1,
        },
    })


# ── v3.0: per-camera MJPEG ────────────────────
@app.route("/video/<int:camera_id>")
def video_camera(camera_id: int):
    return Response(
        generate_frames_for_camera(camera_id),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


# ── v3.0: live recognition SSE stream ─────────
@app.route("/api/v1/live")
def api_live_stream():
    """
    Server-Sent Events stream of recognition results.
    Frontend: const es = new EventSource('/api/v1/live');
    """
    def event_generator():
        while True:
            with _lock:
                recog = dict(_recognition_state)
            data = {
                "timestamp": datetime.now().isoformat(),
                "persons": [
                    {"track_id": tid, **info}
                    for tid, info in recog.items()
                ],
            }
            yield f"data: {json.dumps(data)}\n\n"
            time.sleep(0.5)

    return Response(
        stream_with_context(event_generator()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ── v3.0: recognition capabilities ────────────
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
        "deepsort": {
            "available": True,
            "max_age":   cfg.DEEPSORT_MAX_AGE,
        },
        "cameras": [
            {
                "id":      w.camera_index,
                "healthy": w.is_healthy(),
                "thread":  w.name,
            }
            for w in _camera_workers
        ] if _camera_workers else [{"id": 0, "healthy": camera_active, "thread": "main"}],
    })


# ── v3.0: hot-reload face encodings ───────────
@app.route("/api/v1/faces/reload", methods=["POST"])
def api_reload_faces():
    if not v3_available["face"]:
        return jsonify({"error": "face_recognition module not available"}), 503
    n = face_module.load_known_faces(force_reload=True)
    global _face_encodings_count
    _face_encodings_count = n
    logger.info("Face encodings reloaded: %d", n)
    return jsonify({"status": "reloaded", "encodings": n})


# ── v3.0: identify from uploaded image ────────
@app.route("/api/v1/recognize", methods=["POST"])
def api_recognize_image():
    """
    Identify a person from a base64 image upload.
    Returns face + ReID results.
    """
    body = request.get_json(force=True) or {}
    b64  = body.get("image", "")
    if not b64:
        return jsonify({"error": "No image provided"}), 400
    if "," in b64:
        b64 = b64.split(",", 1)[1]
    try:
        img_bytes = base64.b64decode(b64)
        img_arr   = np.frombuffer(img_bytes, np.uint8)
        frame_bgr = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
        if frame_bgr is None:
            raise ValueError("Invalid image data")
    except Exception as e:
        return jsonify({"error": f"Image decode failed: {e}"}), 400

    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    thresholds = cfg.THRESHOLDS[cfg.DEFAULT_THRESHOLD_PROFILE]
    results    = []

    face_results = []
    if v3_available["face"] and face_module.is_available():
        face_results = face_module.recognize_faces(
            frame_rgb,
            tolerance=cfg.FACE_TOLERANCE,
            model=cfg.FACE_MODEL,
        )

    reid_result = None
    if v3_available["reid"] and reid_module.is_available():
        reid_result = reid_module.identify_person(
            frame_bgr, threshold=cfg.REID_THRESHOLD
        )

    # Fuse for each detected face
    for fr in face_results:
        decision = utils_v3.decide_identity(
            fr, reid_result,
            face_threshold=thresholds["face"],
            reid_threshold=thresholds["reid"],
        )
        results.append({
            "face_box":   {"top": fr["top"], "right": fr["right"],
                           "bottom": fr["bottom"], "left": fr["left"]},
            "decision":   decision,
        })

    # If no faces detected, try ReID only
    if not face_results and reid_result:
        results.append({"face_box": None, "decision": utils_v3.decide_identity(
            None, reid_result,
            face_threshold=thresholds["face"],
            reid_threshold=thresholds["reid"],
        )})

    return jsonify({
        "results":    results,
        "face_count": len(face_results),
        "timestamp":  datetime.now().isoformat(),
    })


# ── Students CRUD (v2.0) ──────────────────────
@app.route("/api/v1/students", methods=["GET"])
def api_list_students():
    return jsonify({"students": db.get_all_students()})

@app.route("/api/v1/students/<uid>", methods=["GET"])
def api_get_student(uid):
    student = db.find_student_by_uid(uid)
    if not student:
        return jsonify({"error": "Student not found"}), 404
    student["images"]  = get_student_images(uid)
    student["history"] = db.get_student_access_history(uid, limit=10)
    return jsonify(student)

@app.route("/api/v1/students", methods=["POST"])
def api_add_student():
    body = request.get_json(force=True) or {}
    uid  = str(body.get("uid", "")).strip()
    name = body.get("name", "").strip()
    if not uid or not name:
        return jsonify({"error": "uid and name are required"}), 400
    if db.find_student_by_uid(uid):
        return jsonify({"error": "Student with this UID already exists"}), 409
    student_id = db.add_student(
        uid=uid, name=name, major=body.get("major", "N/A"),
        year=body.get("year", "N/A"), role=body.get("role", "student"),
        zones=body.get("zones", ["main_entrance"]),
    )
    return jsonify({"status": "created", "id": student_id, "uid": uid}), 201

@app.route("/api/v1/students/<uid>", methods=["PATCH"])
def api_update_student(uid):
    body = request.get_json(force=True) or {}
    if db.update_student(uid, **body):
        return jsonify({"status": "updated", "uid": uid})
    return jsonify({"error": "Student not found or no valid fields"}), 404

@app.route("/api/v1/students/<uid>", methods=["DELETE"])
def api_delete_student(uid):
    if db.delete_student(uid):
        return jsonify({"status": "deleted", "uid": uid})
    return jsonify({"error": "Student not found"}), 404

@app.route("/api/v1/students/<uid>/revoke", methods=["POST"])
def api_revoke_card(uid):
    body   = request.get_json(force=True) or {}
    reason = body.get("reason", "Card lost or stolen")
    if db.revoke_student(uid, reason):
        return jsonify({"status": "revoked", "uid": uid, "reason": reason})
    return jsonify({"error": "Student not found or already revoked"}), 404

@app.route("/api/v1/students/<uid>/reactivate", methods=["POST"])
def api_reactivate_card(uid):
    if db.reactivate_student(uid):
        return jsonify({"status": "reactivated", "uid": uid})
    return jsonify({"error": "Student not found"}), 404

@app.route("/api/v1/logs", methods=["GET"])
def api_logs():
    limit = request.args.get("limit", 50, type=int)
    return jsonify({"logs": db.get_access_logs(min(limit, 500))})

@app.route("/api/v1/logs/export", methods=["GET"])
def api_export_logs():
    import csv, io
    logs = db.get_access_logs(limit=10000)
    if not logs:
        return jsonify({"error": "No logs to export"}), 404
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=logs[0].keys())
    writer.writeheader()
    writer.writerows(logs)
    return Response(output.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=access_log_export.csv"})

@app.route("/api/v1/stats", methods=["GET"])
def api_stats():
    return jsonify(db.get_stats())


# ─────────────────────────────────────────────
#  Entry Point
# ─────────────────────────────────────────────
if __name__ == "__main__":
    os.makedirs(ASSETS_DIR, exist_ok=True)
    os.makedirs(os.path.join(STATIC_DIR, "intruder_snapshots"), exist_ok=True)
    os.makedirs(os.path.join(STATIC_DIR, "captures"), exist_ok=True)
    os.makedirs(cfg.INTRUDERS_DIR, exist_ok=True)

    # Start v3.0 camera + recognition worker
    t = threading.Thread(target=camera_worker_v3, daemon=True, name="camera-v3")
    t.start()

    logger.info("=" * 60)
    logger.info("  FSSM — Smart University Security System  v3.0")
    logger.info("  Face recognition : %s (%d encodings)",
                "✓" if v3_available["face"] else "✗", _face_encodings_count)
    logger.info("  ReID             : %s (%d UIDs)",
                "✓" if v3_available["reid"] else "✗", _reid_refs_count)
    logger.info("  Multi-camera     : %s (%d workers)",
                "✓" if _camera_workers else "✗", len(_camera_workers))
    logger.info("  Dashboard        : http://127.0.0.1:5000")
    logger.info("  API status       : http://127.0.0.1:5000/api/v1/status")
    logger.info("  Recognition SSE  : http://127.0.0.1:5000/api/v1/live")
    logger.info("=" * 60)

    app.run(debug=False, host="0.0.0.0", port=5000, use_reloader=False)
