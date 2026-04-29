"""
============================================================
  UniSec FSSM v5.0 — Main Flask Application
  ──────────────────────────────────────────
  New in v5:
   • /register page + API
   • /capture page (post-registration redirect)
   • Self-learning integration in scan route
   • /api/v1/admin/* secured endpoints
   • /api/v1/config GET/PATCH (threshold management)
   • /api/v1/logs/export CSV
   • /api/v1/self-learning/log
   • /api/v1/members/capture_server (server-side capture)
   • All v4 routes preserved
============================================================
"""

import os
import json
import shutil
import base64
import logging
import threading
import time
import io
from functools import wraps
from logging.handlers import RotatingFileHandler
from datetime import datetime

import cv2
import numpy as np
from flask import (Flask, render_template, request, jsonify,
                   send_from_directory, Response, stream_with_context,
                   redirect, url_for, session)
from ultralytics import YOLO
from werkzeug.security import check_password_hash

import database as db
import config as cfg
import utils as utils_v3
import camera_manager
import telegram_bot
import registration as reg_module
import self_learning as sl_module

# ── v3/v4 modules (graceful degradation) ─────────────────
v3_available = {"face": False, "reid": False}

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

# ── Logging ───────────────────────────────────────────────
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

# ── App ───────────────────────────────────────────────────
app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("FLASK_SECRET", "dev-secret-change-me")

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
STATIC_DIR = os.path.join(BASE_DIR, "static")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

db.init_db()

# ── YOLOv8 ───────────────────────────────────────────────
logger.info("Loading YOLOv8…")
_yolo_model = YOLO(cfg.YOLO_WEIGHTS)
logger.info("YOLOv8 ready.")

# ── Face + ReID ───────────────────────────────────────────
_face_encodings_count = 0
_reid_refs_count      = 0

if v3_available["face"]:
    _face_encodings_count = face_module.load_known_faces()
    logger.info("Face module: %d encodings.", _face_encodings_count)

def _init_reid_module():
    global _reid_refs_count
    try:
        ok = reid_module.load_model(cfg.REID_BACKBONE)
        if ok:
            _reid_refs_count = reid_module.build_reference_db()
    except Exception as e:
        logger.warning("ReID init failed: %s", e)
        v3_available["reid"] = False

if v3_available["reid"]:
    if cfg.REID_LOAD_ASYNC:
        threading.Thread(target=_init_reid_module, daemon=True, name="reid-init").start()
    else:
        _init_reid_module()

# ── Telegram ──────────────────────────────────────────────
if cfg.TELEGRAM_BOT_TOKEN and cfg.TELEGRAM_CHAT_ID:
    telegram_bot.configure(cfg.TELEGRAM_BOT_TOKEN, cfg.TELEGRAM_CHAT_ID,
                           cfg.TELEGRAM_COOLDOWN_S)

# ── Shared state ──────────────────────────────────────────
_lock              = threading.Lock()
person_detected    = False
latest_frame       = None
latest_raw_frame   = None
camera_active      = False
_active_camera_id  = str(cfg.CAMERA_INDEX)
_recognition_state: dict = {}


# ─────────────────────────────────────────────
#  Placeholder
# ─────────────────────────────────────────────
def _make_placeholder():
    img = np.zeros((360, 640, 3), dtype=np.uint8)
    cv2.putText(img, "Camera not available", (110, 170),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (60, 60, 60), 2)
    _, buf = cv2.imencode(".jpg", img)
    return buf.tobytes()

PLACEHOLDER_FRAME = _make_placeholder()


def admin_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if not session.get("admin_user"):
            if request.path.startswith("/api/"):
                return jsonify({"error": "admin authentication required"}), 401
            return redirect(url_for("admin_login_page", next=request.path))
        return fn(*args, **kwargs)
    return wrapper


def _camera_source_label(camera_id: str | None = None) -> str:
    cam_id = str(camera_id or camera_manager.cam_manager.active_id or _active_camera_id)
    for cam in camera_manager.cam_manager.list_cameras():
        if str(cam.get("id")) == cam_id:
            return str(cam.get("source", cam_id))
    return cam_id


def _folder_size(path: str) -> int:
    total = 0
    if not os.path.exists(path):
        return total
    for root, _, files in os.walk(path):
        for fname in files:
            try:
                total += os.path.getsize(os.path.join(root, fname))
            except OSError:
                pass
    return total


def _system_status() -> dict:
    status = {
        "cpu_percent": None,
        "memory_percent": None,
        "storage_bytes": _folder_size(ASSETS_DIR),
        "models_bytes": _folder_size(os.path.join(BASE_DIR, "models")),
        "camera_active": camera_active,
        "cameras": camera_manager.cam_manager.list_cameras(),
    }
    try:
        import psutil
        status["cpu_percent"] = psutil.cpu_percent(interval=0.0)
        status["memory_percent"] = psutil.virtual_memory().percent
    except Exception:
        pass
    return status


# ─────────────────────────────────────────────
#  Camera worker (v5 — FPS-optimized with async recognition)
# ─────────────────────────────────────────────
_recog_thread = None
_recog_lock   = threading.Lock()
_latest_face_results: list = []   # shared between recog thread and camera loop


def _run_recognition_async(frame_bgr, cfg_obj, v3_avail, face_mod):
    """Run face recognition in background thread — never blocks camera loop."""
    global _latest_face_results
    try:
        results = []
        if v3_avail["face"] and face_mod.is_available():
            results = face_mod.recognize_faces(
                frame_bgr,
                tolerance=cfg_obj.FACE_TOLERANCE,
                model=cfg_obj.FACE_MODEL,
                scale=cfg_obj.FACE_SCALE,
                preprocess=True,
                max_faces=2,    # only process 2 largest faces
            )
        with _recog_lock:
            _latest_face_results = results
    except Exception as e:
        logger.debug("Async recognition error: %s", e)


def camera_worker_v5():
    global person_detected, latest_frame, latest_raw_frame, camera_active
    global _recog_thread

    try:
        from tracker import PersonTracker
        tracker = PersonTracker(max_age=cfg.DEEPSORT_MAX_AGE, min_hits=cfg.DEEPSORT_MIN_HITS)
    except Exception:
        tracker = None

    track_states: dict = {}
    thresholds = cfg.THRESHOLDS[cfg.DEFAULT_THRESHOLD_PROFILE]
    frame_count = 0
    fps = 0.0
    fps_frame_count = 0
    fps_t0 = time.monotonic()
    was_detected = False

    sl_enabled = db.get_config("self_learning_enabled", "true").lower() == "true"

    if cfg.AUTO_START_CAMERA and not camera_manager.cam_manager.active_stream:
        camera_manager.cam_manager.start_camera(_active_camera_id)

    while True:
        success, raw_frame = camera_manager.cam_manager.get_active_raw_frame()
        if not success or raw_frame is None:
            camera_active = False
            time.sleep(0.05)
            continue

        camera_active = True
        frame_count  += 1
        fps_frame_count += 1

        if fps_frame_count >= 30:
            now = time.monotonic()
            fps = fps_frame_count / max(now - fps_t0, 0.001)
            fps_t0 = now
            fps_frame_count = 0

        # ── Preprocess ONCE — same frame for everything ───
        frame_display = raw_frame.copy()
        frame_detect_bgr = raw_frame.copy()

        # ── FPS-optimized: kick off recognition in background thread ──
        run_recog = (frame_count % cfg.RECOGNITION_EVERY_N_FRAMES == 0)
        if run_recog and (v3_available["face"] or v3_available["reid"]):
            # Only start if previous recognition is done
            if _recog_thread is None or not _recog_thread.is_alive():
                _recog_thread = threading.Thread(
                    target=_run_recognition_async,
                    args=(frame_detect_bgr.copy(), cfg, v3_available, face_module),
                    daemon=True,
                )
                _recog_thread.start()

        # ── Read latest recognition results (non-blocking) ──
        with _recog_lock:
            face_results = list(_latest_face_results)

        if frame_count % 300 == 0:
            lum = face_module.frame_luminance(raw_frame) if v3_available["face"] else 0.0
            logger.debug(
                "Frame read: fps=%.2f shape=%s luminance=%.1f",
                fps, raw_frame.shape, lum,
            )

        # ── YOLO detection ────────────────────────────────
        results = _yolo_model(frame_display, verbose=False)
        detections = []
        for r in results:
            for box in r.boxes:
                cls  = int(box.cls[0])
                conf = float(box.conf[0])
                if _yolo_model.names[cls] != "person" or conf < cfg.YOLO_CONF:
                    continue
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                
                # FIX: Filter out tiny false positive boxes
                if (y2 - y1) < 60 or (x2 - x1) < 40:
                    continue
                    
                detections.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2, "confidence": conf})

        # FIX: Apply NMS to remove overlapping/duplicate boxes
        final_detections = []
        for d in sorted(detections, key=lambda x: x["confidence"], reverse=True):
            keep = True
            for fd in final_detections:
                ix1 = max(d["x1"], fd["x1"])
                iy1 = max(d["y1"], fd["y1"])
                ix2 = min(d["x2"], fd["x2"])
                iy2 = min(d["y2"], fd["y2"])
                inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                area_d = (d["x2"] - d["x1"]) * (d["y2"] - d["y1"])
                area_fd = (fd["x2"] - fd["x1"]) * (fd["y2"] - fd["y1"])
                iou = inter / (area_d + area_fd - inter + 1e-6)
                if iou > 0.4:  # If overlap > 40%, it's a duplicate
                    keep = False
                    break
            if keep:
                final_detections.append(d)
        detections = final_detections

        detected = len(detections) > 0

        # ── Tracking ──────────────────────────────────────
        if tracker:
            tracks = tracker.update(detections, frame_display)
        else:
            tracks = [{"track_id": i, **d, "uid": None, "name": None,
                       "confidence": d["confidence"], "method": "det"}
                      for i, d in enumerate(detections)]

        active_ids = {t["track_id"] for t in tracks}
        if tracker:
            tracker.clear_stale(active_ids)

        # ── Match face results to tracks (non-blocking) ───
        for t in tracks:
            tid = t["track_id"]
            if tid not in track_states:
                track_states[tid] = {
                    "uid": None, "name": "Unknown", "confidence": 0.0,
                    "method": "none", "unknown_frames": 0, "last_checked": 0.0,
                    "last_presence_logged": 0.0, "last_unknown_logged": 0.0,
                }
            state = track_states[tid]
            now   = time.monotonic()

            if (state["uid"] is not None
                    and state["confidence"] >= cfg.IDENTITY_CACHE_CONF_MIN
                    and (now - state["last_checked"]) < cfg.IDENTITY_CACHE_TTL_S):
                continue

            x1, y1, x2, y2 = t["x1"], t["y1"], t["x2"], t["y2"]
            crop = utils_v3.crop_from_box(frame_display, x1, y1, x2, y2)
            if crop.size == 0:
                continue

            face_result = None
            if face_results:
                for fr in face_results:
                    fx = (fr["left"] + fr["right"]) // 2
                    fy = (fr["top"] + fr["bottom"]) // 2
                    if x1 <= fx <= x2 and y1 <= fy <= y2:
                        face_result = fr
                        break

            reid_result = None
            if v3_available["reid"] and reid_module.is_available():
                reid_result = reid_module.identify_person(crop, threshold=cfg.REID_THRESHOLD)

            decision = utils_v3.decide_identity(
                face_result, reid_result,
                face_threshold=thresholds["face"],
                reid_threshold=thresholds["reid"],
            )

            state.update({
                "uid": decision["uid"], "name": decision["name"],
                "confidence": decision["confidence"],
                "method": decision["method"],
                "last_checked": now,
            })

            # ── Self-learning trigger ─────────────────
            if state["uid"] is not None and (now - state.get("last_presence_logged", 0.0)) >= 10:
                cam_source = _camera_source_label(_active_camera_id)
                db.record_detection(
                    uid=state["uid"], name=state["name"],
                    camera_id=_active_camera_id, camera_source=cam_source,
                    detection_type="recognized",
                    confidence=state["confidence"], status="recognized",
                )
                db.mark_attendance(
                    uid=state["uid"], name=state["name"],
                    camera_id=_active_camera_id, camera_source=cam_source,
                )
                state["last_presence_logged"] = now

            if state["uid"] is not None and sl_enabled:
                def _get_frame():
                    with _lock:
                        return raw_frame.copy() if raw_frame is not None else None

                sl_module.trigger_self_learning(
                    uid=state["uid"],
                    confidence=state["confidence"],
                    method=state["method"],
                    get_current_frame_fn=_get_frame,
                    enabled=sl_enabled,
                )

            # ── Intruder detection ────────────────────
            if state["uid"] is None:
                state["unknown_frames"] = state.get("unknown_frames", 0) + 1
                if state["unknown_frames"] >= cfg.INTRUDER_FRAMES_THRESHOLD:
                    snapshot = utils_v3.save_intruder(frame_display)
                    telegram_bot.send_intruder_alert(frame_display, location="main entrance")
                    if (now - state.get("last_unknown_logged", 0.0)) >= 20:
                        db.record_detection(
                            uid=None, name="Unknown",
                            camera_id=_active_camera_id,
                            camera_source=_camera_source_label(_active_camera_id),
                            detection_type="unknown",
                            confidence=state.get("confidence", 0.0),
                            status="alert",
                            snapshot=snapshot,
                        )
                        db.create_alert(
                            "unknown_person",
                            "Unknown person detected",
                            severity="high",
                            camera_id=_active_camera_id,
                            snapshot=snapshot,
                        )
                        state["last_unknown_logged"] = now
                    state["unknown_frames"] = 0
            else:
                state["unknown_frames"] = 0

        with _lock:
            _recognition_state.clear()
            for t in tracks:
                tid = t["track_id"]
                state = track_states.get(tid, {})
                _recognition_state[tid] = {
                    "uid": state.get("uid"), "name": state.get("name", "Unknown"),
                    "confidence": state.get("confidence", 0.0),
                    "method": state.get("method", "none"),
                    "x1": t["x1"], "y1": t["y1"], "x2": t["x2"], "y2": t["y2"],
                }
            person_detected = detected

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

        utils_v3.draw_hud(frame_display, camera_id=_active_camera_id,
                          person_count=len(tracks), fps=fps)

        if detected and not was_detected:
            cv2.imwrite(os.path.join(STATIC_DIR, "detected.jpg"), frame_display)
        was_detected = detected

        ret, buf = cv2.imencode(".jpg", frame_display, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ret:
            if frame_count % 300 == 0:
                mean_bgr = frame_display.mean(axis=(0, 1))
                logger.debug(
                    "MJPEG encode: mean_bgr=(%.1f, %.1f, %.1f)",
                    mean_bgr[0],
                    mean_bgr[1],
                    mean_bgr[2],
                )
            with _lock:
                latest_raw_frame = raw_frame.copy()
                latest_frame = buf.tobytes()


# ─────────────────────────────────────────────
#  MJPEG
# ─────────────────────────────────────────────
def generate_frames():
    while True:
        with _lock:
            fb = latest_frame
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" +
               (fb or PLACEHOLDER_FRAME) + b"\r\n")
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


def delete_user_artifacts(uid: str) -> dict:
    removed = {"images": False, "embedding_cache": False, "reid_cache": False}
    uid_dir = os.path.join(ASSETS_DIR, str(uid))
    if os.path.isdir(uid_dir):
        shutil.rmtree(uid_dir)
        removed["images"] = True

    for path, key in [
        (os.path.join(BASE_DIR, "encodings.pkl"), "embedding_cache"),
        (os.path.join(BASE_DIR, "reid_embeddings.pkl"), "reid_cache"),
    ]:
        if os.path.exists(path):
            try:
                os.remove(path)
                removed[key] = True
            except OSError:
                logger.warning("Could not remove cache file: %s", path)
    return removed


def retrain_system():
    global _face_encodings_count, _reid_refs_count
    if v3_available["face"]:
        _face_encodings_count = face_module.load_known_faces(force_reload=True)
    if v3_available["reid"] and reid_module.is_available():
        _reid_refs_count = reid_module.build_reference_db()


# ─────────────────────────────────────────────
#  Static
# ─────────────────────────────────────────────
@app.route("/assets/<path:filepath>")
def serve_asset(filepath):
    return send_from_directory(ASSETS_DIR, filepath)


# ═══════════════════════════════════════════════
#  PAGES
# ═══════════════════════════════════════════════

@app.route("/")
@admin_required
def dashboard():
    return render_template("index.html")


@app.route("/admin")
@admin_required
def admin_dashboard_page():
    return render_template("index.html")


@app.route("/register")
def register_page():
    return render_template("register.html")


@app.route("/capture")
def capture_page():
    uid  = request.args.get("uid", "")
    name = request.args.get("name", "")
    return render_template("capture.html", uid=uid, name=name)


@app.route("/admin/login", methods=["GET", "POST"])
def admin_login_page():
    if request.method == "GET":
        if session.get("admin_user"):
            return redirect(url_for("admin_dashboard_page"))
        return render_template("admin_login.html")

    body = request.form if request.form else (request.get_json(silent=True) or {})
    username = str(body.get("username", "")).strip()
    password = str(body.get("password", ""))
    admin = db.get_admin_user(username)
    if not admin or not check_password_hash(admin["password_hash"], password):
        db.log_admin_action(username or "unknown", "login_failed", ip=request.remote_addr or "")
        if request.is_json:
            return jsonify({"error": "Invalid username or password"}), 401
        return render_template("admin_login.html", error="Invalid username or password"), 401

    session.clear()
    session["admin_user"] = username
    db.set_admin_last_login(username)
    db.log_admin_action(username, "login", ip=request.remote_addr or "")
    if request.is_json:
        return jsonify({"status": "ok", "redirect": url_for("admin_dashboard_page")})
    return redirect(url_for("admin_dashboard_page"))


@app.route("/admin/logout", methods=["GET", "POST"])
def admin_logout():
    username = session.get("admin_user", "unknown")
    session.clear()
    db.log_admin_action(username, "logout", ip=request.remote_addr or "")
    return redirect(url_for("admin_login_page"))


@app.route("/video")
def video():
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/video/<camera_id>")
def video_camera(camera_id: str):
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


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


# ═══════════════════════════════════════════════
#  REGISTRATION ROUTES
# ═══════════════════════════════════════════════

@app.route("/api/v1/register", methods=["POST"])
def api_register():
    """
    POST /api/v1/register
    Register a new student. On success, returns uid and redirect URL.
    """
    body = request.get_json(force=True) or {}

    result = reg_module.register_student(
        full_name=body.get("full_name", ""),
        student_id=body.get("student_id", ""),
        cne=body.get("cne", ""),
        specialty=body.get("specialty", ""),
        email=body.get("email", ""),
        role=body.get("role", "student"),
        year=body.get("year", "N/A"),
    )

    if not result["success"]:
        return jsonify({
            "status":  "error",
            "message": result["message"],
            "errors":  result["errors"],
        }), 400 if result["errors"] else 409

    uid  = result["uid"]
    name = result["data"]["full_name"]

    return jsonify({
        "status":       "registered",
        "message":      result["message"],
        "uid":          uid,
        "name":         name,
        "redirect_url": f"/capture?uid={uid}&name={name}",
    }), 201


@app.route("/api/v1/register/check", methods=["POST"])
def api_register_check():
    """Check if student_id or CNE already exists before form submit."""
    body       = request.get_json(force=True) or {}
    student_id = str(body.get("student_id", "")).strip().upper()
    cne        = str(body.get("cne", "")).strip().upper()
    result     = {}

    if student_id:
        result["student_id_taken"] = db.find_student_by_uid(student_id) is not None
    if cne:
        result["cne_taken"] = db.find_student_by_cne(cne) is not None

    return jsonify(result)


# ═══════════════════════════════════════════════
#  SCAN ROUTE
# ═══════════════════════════════════════════════

@app.route("/scan", methods=["POST"])
def scan():
    body      = request.get_json(force=True) or {}
    uid       = str(body.get("uid", "")).strip()
    zone_id   = body.get("zone", "main_entrance")
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    client_ip = request.remote_addr or "unknown"
    cam_source = _camera_source_label(_active_camera_id)

    if db.is_brute_force(client_ip):
        db.log_access(uid or "N/A", status="blocked",
                      terminal_ip=client_ip, zone_id=zone_id)
        db.record_detection(uid or None, None, _active_camera_id, cam_source,
                            "access_blocked", status="blocked")
        return jsonify({"status": "blocked",
                        "message": "Too many failed attempts. Terminal blocked.",
                        "timestamp": timestamp}), 429

    with _lock:
        detected = person_detected
        active   = camera_active

    if active and not detected:
        db.log_access(uid or "N/A", status="no_detection",
                      terminal_ip=client_ip, zone_id=zone_id)
        db.record_detection(uid or None, None, _active_camera_id, cam_source,
                            "no_detection", status="no_detection")
        return jsonify({"status": "no_detection",
                        "message": "No person detected. Stand in front of the camera.",
                        "timestamp": timestamp})

    if not uid:
        return jsonify({"error": "UID is required."}), 400

    student = db.find_student_by_uid(uid)
    if not student:
        snap = _save_intruder_snapshot(uid)
        db.record_failed_attempt(client_ip, uid)
        db.log_access(uid, status="denied",
                      terminal_ip=client_ip, zone_id=zone_id, snapshot=snap)
        db.record_detection(uid, "Unknown", _active_camera_id, cam_source,
                            "unknown", status="denied", snapshot=snap)
        db.create_alert("access_denied", f"Unauthorized UID {uid}",
                        severity="high", camera_id=_active_camera_id,
                        snapshot=snap)
        return jsonify({"status": "denied",
                        "message": "Access Denied — Unauthorized UID",
                        "uid": uid,
                        "snapshot": f"/static/intruder_snapshots/{snap}",
                        "timestamp": timestamp})

    if student["status"] == "revoked":
        db.record_failed_attempt(client_ip, uid)
        db.log_access(uid, name=student["name"], status="denied",
                      terminal_ip=client_ip, zone_id=zone_id, detection="revoked")
        db.record_detection(uid, student["name"], _active_camera_id, cam_source,
                            "access_denied", status="revoked")
        return jsonify({"status": "denied",
                        "message": f"Access Denied — Card revoked ({student.get('revoked_reason','N/A')})",
                        "uid": uid, "name": student["name"], "timestamp": timestamp})

    if student["status"] == "suspended":
        db.log_access(uid, name=student["name"], status="denied",
                      terminal_ip=client_ip, zone_id=zone_id, detection="suspended")
        db.record_detection(uid, student["name"], _active_camera_id, cam_source,
                            "access_denied", status="suspended")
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
                      terminal_ip=client_ip, zone_id=zone_id, detection="schedule")
        return jsonify({"status": "outside_hours",
                        "message": f"Access Denied — {schedule_check['reason']}",
                        "uid": uid, "name": student["name"], "timestamp": timestamp})

    with _lock:
        recog = dict(_recognition_state)

    recognition_match = next((v for v in recog.values() if v.get("uid") == uid), None)

    images = get_student_images(uid)
    db.log_access(uid, name=student["name"], status="granted",
                  terminal_ip=client_ip, zone_id=zone_id,
                  confidence=recognition_match.get("confidence", 0.0) if recognition_match else 0.0,
                  method=recognition_match.get("method", "nfc_only") if recognition_match else "nfc_only")
    db.record_detection(
        uid, student["name"], _active_camera_id, cam_source,
        "access_granted",
        confidence=recognition_match.get("confidence", 0.0) if recognition_match else 0.0,
        status="granted",
    )
    db.mark_attendance(uid, student["name"], _active_camera_id, cam_source)

    logger.info("ACCESS GRANTED: uid=%s name=%s zone=%s", uid, student["name"], zone_id)

    return jsonify({
        "status":    "granted",
        "name":      student["name"],
        "uid":       uid,
        "major":     student.get("major", "N/A"),
        "year":      student.get("year", "N/A"),
        "cne":       student.get("cne", ""),
        "role":      student.get("role", "student"),
        "images":    images,
        "timestamp": timestamp,
        "recognition": {
            "face_confidence": recognition_match.get("confidence") if recognition_match else None,
            "method":          recognition_match.get("method", "nfc_only") if recognition_match else "nfc_only",
            "auto_identified": recognition_match is not None,
        },
    })


def _save_intruder_snapshot(uid: str) -> str:
    snap_dir = os.path.join(STATIC_DIR, "intruder_snapshots")
    os.makedirs(snap_dir, exist_ok=True)
    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f"intruder_{uid}_{ts}.jpg"
    live = os.path.join(STATIC_DIR, "detected.jpg")
    if os.path.exists(live):
        shutil.copy(live, os.path.join(snap_dir, name))
    return name


# ═══════════════════════════════════════════════
#  MEMBER CAPTURE ROUTES
# ═══════════════════════════════════════════════

@app.route("/api/v1/members/capture", methods=["POST"])
def api_capture_member():
    """Fixed capture route with BGR→RGB, CLAHE, stability, quality check."""
    from capture_fixed import capture_member_fixed
    return capture_member_fixed()


@app.route("/api/v1/members/capture_server", methods=["POST"])
def api_capture_server():
    """Server-side capture using the live camera frame (avoids browser sync)."""
    from capture_fixed import capture_from_live_frame

    body = request.get_json(force=True) or {}
    uid  = str(body.get("uid", "")).strip()
    if not uid:
        return jsonify({"status": "error", "message": "uid required"}), 400

    with _lock:
        frame_bgr = latest_raw_frame.copy() if latest_raw_frame is not None else None

    if frame_bgr is None:
        return jsonify({"status": "error", "message": "No live frame available."}), 503

    result = capture_from_live_frame(uid, frame_bgr)
    return jsonify(result)


@app.route("/api/v1/members", methods=["POST"])
def api_add_member():
    """Finalize member registration + trigger retraining."""
    body  = request.get_json(force=True) or {}
    uid   = str(body.get("uid", "")).strip()
    name  = body.get("name", "").strip()
    major = body.get("major")
    year  = body.get("year")
    role  = body.get("role")
    cne   = body.get("cne")
    email = body.get("email")

    if not uid or not name:
        return jsonify({"error": "uid and name are required"}), 400

    uid_dir = os.path.join(ASSETS_DIR, uid)
    captures = (
        len([f for f in os.listdir(uid_dir)
             if os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS])
        if os.path.isdir(uid_dir) else 0
    )

    if captures == 0:
        return jsonify({"error": "No face captures found. Capture images first."}), 400

    existing = db.find_student_by_uid(uid)
    if existing:
        db.update_student(
            uid,
            name=name,
            major=major or existing.get("major", "N/A"),
            year=year or existing.get("year", "N/A"),
            role=role or existing.get("role", "student"),
            cne=cne if cne is not None else existing.get("cne", ""),
            email=email if email is not None else existing.get("email", ""),
            capture_count=captures,
        )
    else:
        db.add_student(uid=uid, name=name, major=major or "N/A", year=year or "N/A",
                       role=role or "student", cne=cne or "", email=email or "")
        db.update_student(uid, capture_count=captures)

    threading.Thread(target=retrain_system, daemon=True, name="retrain").start()
    logger.info("Member finalized: uid=%s name=%s captures=%d", uid, name, captures)

    return jsonify({
        "status":   "created",
        "uid":      uid, "name": name,
        "captures": captures, "training": "started",
    })


# ═══════════════════════════════════════════════
#  LEGACY ROUTES (v4 compat)
# ═══════════════════════════════════════════════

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
        return jsonify({"error": "No image"}), 400
    if "," in b64:
        b64 = b64.split(",", 1)[1]
    try:
        img_bytes = base64.b64decode(b64)
    except Exception as e:
        return jsonify({"error": str(e)}), 400
    captures_dir = os.path.join(STATIC_DIR, "captures")
    os.makedirs(captures_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    filename = f"capture_{ts}.jpg"
    with open(os.path.join(captures_dir, filename), "wb") as f:
        f.write(img_bytes)
    return jsonify({"status": "success", "filename": filename,
                    "url": f"/static/captures/{filename}",
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")})


# ═══════════════════════════════════════════════
#  API v1
# ═══════════════════════════════════════════════

@app.route("/api/v1/status")
def api_status():
    with _lock:
        detected = person_detected
        active   = camera_active
    return jsonify({
        "system": "online", "version": "5.0",
        "camera": {"active": active, "person_detected": detected},
        "manual_mode": not active,
        "stats": db.get_stats(),
        "capabilities": {
            "face_recognition": v3_available["face"],
            "reid":             v3_available["reid"],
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


# ── Config management ─────────────────────────
@app.route("/api/v1/admin/dashboard")
@admin_required
def api_admin_dashboard():
    return jsonify({
        "stats": db.get_dashboard_stats(),
        "users": db.get_all_students(include_revoked=True),
        "attendance": db.get_attendance(limit=200),
        "logs": db.get_access_logs(limit=100),
        "detections": db.get_detection_logs(limit=100),
        "alerts": db.get_alerts(limit=100),
        "system": _system_status(),
        "charts": {
            "attendance_per_day": db.get_attendance_per_day(days=14),
            "most_active_users": db.get_most_active_users(limit=10),
            "detection_frequency": db.get_detection_frequency(hours=24),
        },
    })


@app.route("/api/v1/admin/attendance")
@admin_required
def api_admin_attendance():
    day = request.args.get("day")
    return jsonify({"attendance": db.get_attendance(day=day, limit=1000)})


@app.route("/api/v1/admin/detections")
@admin_required
def api_admin_detections():
    return jsonify({"detections": db.get_detection_logs(limit=request.args.get("limit", 200, type=int))})


@app.route("/api/v1/admin/alerts")
@admin_required
def api_admin_alerts():
    return jsonify({"alerts": db.get_alerts(limit=request.args.get("limit", 200, type=int))})


@app.route("/api/v1/admin/system")
@admin_required
def api_admin_system():
    return jsonify(_system_status())


@app.route("/api/v1/admin/students/<uid>", methods=["DELETE"])
@admin_required
def api_admin_delete_student(uid):
    return api_delete_student(uid)


@app.route("/api/v1/admin/train", methods=["POST"])
@admin_required
def api_admin_train():
    db.log_admin_action(session.get("admin_user", "admin"), "train_model",
                        ip=request.remote_addr or "")
    threading.Thread(target=retrain_system, daemon=True, name="admin-retrain").start()
    return jsonify({"status": "training_started"})


@app.route("/api/v1/config", methods=["GET"])
def api_get_config():
    return jsonify(db.get_all_config())


@app.route("/api/v1/config", methods=["PATCH"])
def api_update_config():
    body = request.get_json(force=True) or {}
    allowed_keys = {
        "face_confidence_threshold", "reid_confidence_threshold",
        "intruder_frames_threshold", "telegram_enabled",
        "self_learning_enabled", "nfc_required",
    }
    updated = {}
    for key, value in body.items():
        if key in allowed_keys:
            db.set_config(key, str(value))
            updated[key] = str(value)
    return jsonify({"status": "updated", "fields": updated})


# ── Students CRUD ─────────────────────────────
@app.route("/api/v1/students", methods=["GET"])
def api_list_students():
    include_revoked = request.args.get("include_revoked", "false") == "true"
    return jsonify({"students": db.get_all_students(include_revoked=include_revoked)})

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
                         cne=body.get("cne", ""), email=body.get("email", ""),
                         zones=body.get("zones", ["main_entrance"]))
    return jsonify({"status": "created", "id": sid, "uid": uid}), 201

@app.route("/api/v1/students/<uid>", methods=["PATCH"])
def api_update_student(uid):
    body = request.get_json(force=True) or {}
    if db.update_student(uid, **body):
        return jsonify({"status": "updated", "uid": uid})
    return jsonify({"error": "Not found"}), 404

@app.route("/api/v1/students/<uid>", methods=["DELETE"])
@admin_required
def api_delete_student(uid):
    if db.delete_student(uid):
        removed = delete_user_artifacts(uid)
        threading.Thread(target=retrain_system, daemon=True, name="retrain-after-delete").start()
        db.log_admin_action(session.get("admin_user", "admin"), "delete_user",
                            target=uid, detail=json.dumps(removed),
                            ip=request.remote_addr or "")
        return jsonify({"status": "deleted", "uid": uid, "removed": removed})
    return jsonify({"error": "Not found"}), 404

@app.route("/api/v1/students/<uid>/revoke", methods=["POST"])
def api_revoke_card(uid):
    body   = request.get_json(force=True) or {}
    reason = body.get("reason", "Manual revocation")
    if db.revoke_student(uid, reason):
        return jsonify({"status": "revoked", "uid": uid, "reason": reason})
    return jsonify({"error": "Not found"}), 404

@app.route("/api/v1/students/<uid>/reactivate", methods=["POST"])
def api_reactivate_card(uid):
    if db.reactivate_student(uid):
        return jsonify({"status": "reactivated", "uid": uid})
    return jsonify({"error": "Not found"}), 404


# ── Logs ──────────────────────────────────────
@app.route("/api/v1/logs", methods=["GET"])
def api_logs():
    limit = request.args.get("limit", 50, type=int)
    return jsonify({"logs": db.get_access_logs(min(limit, 500))})

@app.route("/api/v1/logs/export", methods=["GET"])
def api_export_logs():
    import csv as csv_mod
    logs = db.get_access_logs(limit=10000)
    if not logs:
        return jsonify({"error": "No logs"}), 404
    output = io.StringIO()
    writer = csv_mod.DictWriter(output, fieldnames=logs[0].keys())
    writer.writeheader()
    writer.writerows(logs)
    return Response(output.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=access_logs.csv"})

@app.route("/api/v1/students/export", methods=["GET"])
def api_export_students():
    """Export students as CSV."""
    import csv as csv_mod
    students = db.get_all_students(include_revoked=True)
    if not students:
        return jsonify({"error": "No students"}), 404
    output = io.StringIO()
    fieldnames = [k for k in students[0].keys() if k != "zones"]
    writer = csv_mod.DictWriter(output, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(students)
    return Response(output.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=students.csv"})

@app.route("/api/v1/self-learning/log", methods=["GET"])
def api_sl_log():
    return jsonify({"log": db.get_self_learning_log(limit=50)})

@app.route("/api/v1/self-learning/force/<uid>", methods=["POST"])
def api_force_sl(uid):
    def _get_frame():
        with _lock:
            if latest_raw_frame is not None:
                return latest_raw_frame.copy()
            if latest_frame is None:
                return None
            arr = np.frombuffer(latest_frame, np.uint8)
            return cv2.imdecode(arr, cv2.IMREAD_COLOR)

    result = sl_module.force_retrain_uid(uid, _get_frame)
    return jsonify(result)


# ── Training ──────────────────────────────────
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


# ── Stats ──────────────────────────────────────
@app.route("/api/v1/stats", methods=["GET"])
def api_stats():
    return jsonify(db.get_stats())

@app.route("/api/v1/stats/registration", methods=["GET"])
def api_reg_stats():
    return jsonify(reg_module.get_registration_stats())


# ── Camera management ─────────────────────────
@app.route("/api/v1/cameras", methods=["GET"])
def api_list_cameras():
    return jsonify({"cameras": camera_manager.cam_manager.list_cameras(),
                    "active": _active_camera_id})

@app.route("/api/v1/cameras/detect", methods=["POST"])
def api_detect_cameras():
    camera_manager.cam_manager._detect_usb_cameras()
    return jsonify({"cameras": camera_manager.cam_manager.list_cameras()})

@app.route("/api/v1/cameras/switch", methods=["POST"])
def api_switch_camera():
    global _active_camera_id
    body   = request.get_json(force=True) or {}
    cam_id = str(body.get("camera_id", "0")).strip()
    if not camera_manager.cam_manager.start_camera(cam_id):
        return jsonify({"error": f"Cannot connect to camera: {cam_id}"}), 400
    _active_camera_id = cam_id
    return jsonify({"status": "switched", "camera_id": cam_id})

@app.route("/api/v1/cameras/rtsp", methods=["POST"])
def api_add_rtsp():
    body  = request.get_json(force=True) or {}
    url   = body.get("url", "").strip()
    label = body.get("label", "IP Camera")
    if not url:
        return jsonify({"error": "url is required"}), 400
    try:
        sid = camera_manager.cam_manager.add_camera(url, label)
        return jsonify({"status": "registered", "camera_id": sid, "source": url})
    except ValueError as e:
        return jsonify({"error": str(e)}), 400


# ── Telegram ──────────────────────────────────
@app.route("/api/v1/telegram/configure", methods=["POST"])
def api_telegram_configure():
    body    = request.get_json(force=True) or {}
    token   = body.get("token", "").strip()
    chat_id = body.get("chat_id", "").strip()
    if not token or not chat_id:
        return jsonify({"error": "token and chat_id required"}), 400
    telegram_bot.configure(token, chat_id, float(body.get("cooldown", 30)))
    return jsonify({"status": "configured"})

@app.route("/api/v1/telegram/test", methods=["POST"])
def api_telegram_test():
    return jsonify(telegram_bot.test_connection())

@app.route("/api/v1/telegram/status", methods=["GET"])
def api_telegram_status():
    return jsonify({"configured": telegram_bot.is_configured()})


# ── Recognition status ────────────────────────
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
            "available":          v3_available["reid"],
            "references_indexed": _reid_refs_count,
            "backbone":           cfg.REID_BACKBONE,
            "threshold":          cfg.REID_THRESHOLD,
        },
        "deepsort": {"available": True, "max_age": cfg.DEEPSORT_MAX_AGE},
        "self_learning": {
            "enabled": db.get_config("self_learning_enabled", "true") == "true",
        },
    })


# ─────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────
if __name__ == "__main__":
    for d in [ASSETS_DIR,
              os.path.join(STATIC_DIR, "intruder_snapshots"),
              os.path.join(STATIC_DIR, "captures")]:
        os.makedirs(d, exist_ok=True)

    t = threading.Thread(target=camera_worker_v5, daemon=True, name="camera-v5")
    t.start()

    logger.info("=" * 60)
    logger.info("  UniSec FSSM v5.0 — Smart Access Control Platform")
    logger.info("  Registration    : http://127.0.0.1:5000/register")
    logger.info("  Dashboard       : http://127.0.0.1:5000")
    logger.info("  API             : http://127.0.0.1:5000/api/v1/status")
    logger.info("  Face recognition: %s (%d encodings)",
                "✓" if v3_available["face"] else "✗", _face_encodings_count)
    logger.info("  ReID            : %s (%d UIDs)",
                "✓" if v3_available["reid"] else "✗", _reid_refs_count)
    logger.info("  Self-learning   : %s",
                db.get_config("self_learning_enabled", "true"))
    logger.info("  Telegram alerts : %s",
                "✓" if telegram_bot.is_configured() else "✗ (not configured)")
    logger.info("=" * 60)

    app.run(debug=False, host="0.0.0.0", port=5000, use_reloader=False)
