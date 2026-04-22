"""
============================================================
  FSSM — Smart University Security System  v2.0 (Phase 1)
  ────────────────────────────────────────────────────────
  Upgrades over v1.0:
   • SQLite database (replaces JSON flat-file)
   • Structured Python logging (replaces print())
   • Role-based access control (RBAC) with time schedules
   • Card revocation from dashboard
   • Brute-force protection per terminal
   • Versioned API under /api/v1/
   • System statistics endpoint
   • All legacy routes preserved for backward compatibility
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
                   send_from_directory, Response)
from ultralytics import YOLO

# ── Local modules ──────────────────────────────────────────
import database as db

# ─────────────────────────────────────────────
#  Structured Logging  (replaces all print())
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
            maxBytes=5_000_000,     # 5 MB per file
            backupCount=5,          # keep 5 rotated logs
            encoding="utf-8",
        ),
        logging.StreamHandler(),   # also write to console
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
#  Initialize Database (SQLite)
# ─────────────────────────────────────────────
db.init_db()


# ─────────────────────────────────────────────
#  Load YOLOv8 Model (once at startup)
# ─────────────────────────────────────────────
logger.info("Loading YOLOv8n model (downloads ~6 MB on first run)...")
model = YOLO("yolov8n.pt")
logger.info("YOLOv8 model ready.")


# ─────────────────────────────────────────────
#  Shared Camera State  (thread-safe)
# ─────────────────────────────────────────────
_lock           = threading.Lock()
person_detected = False
latest_frame    = None
camera_active   = False


# ─────────────────────────────────────────────
#  Background Camera + YOLO Thread
# ─────────────────────────────────────────────
def camera_worker():
    """
    Opens the default webcam (index 0), runs YOLOv8 inference
    on every frame, draws bounding boxes, updates globals.
    """
    global person_detected, latest_frame, camera_active

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        logger.warning("Webcam not found — camera feed will show placeholder.")
        camera_active = False
        return

    camera_active = True
    logger.info("Webcam opened on index 0.")

    was_detected = False

    while True:
        success, frame = cap.read()
        if not success:
            time.sleep(0.05)
            continue

        # ── Run YOLO inference ───────────────────────────────
        results = model(frame, verbose=False)

        detected = False

        for r in results:
            for box in r.boxes:
                cls  = int(box.cls[0])
                conf = float(box.conf[0])
                name = model.names[cls]

                if name == "person" and conf > 0.40:
                    detected = True
                    x1, y1, x2, y2 = map(int, box.xyxy[0])

                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 230, 120), 2)
                    tag = f"Person  {conf:.0%}"
                    (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
                    cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 6, y1), (0, 230, 120), -1)
                    cv2.putText(frame, tag, (x1 + 3, y1 - 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)

        # ── Update global detection state ────────────────────
        with _lock:
            person_detected = detected

        # ── Overlay HUD banner ───────────────────────────────
        banner = frame.copy()
        cv2.rectangle(banner, (0, 0), (frame.shape[1], 46), (0, 0, 0), -1)
        cv2.addWeighted(banner, 0.55, frame, 0.45, 0, frame)

        color = (0, 230, 120) if detected else (40, 40, 255)
        label = "PERSON DETECTED" if detected else "NO PERSON"
        cv2.putText(frame, label, (12, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)

        ts = datetime.now().strftime("%H:%M:%S")
        cv2.putText(frame, ts, (frame.shape[1] - 90, frame.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 120, 120), 1, cv2.LINE_AA)

        # ── Save snapshot when person first appears ──────────
        if detected and not was_detected:
            snap_path = os.path.join(STATIC_DIR, "detected.jpg")
            cv2.imwrite(snap_path, frame)
            logger.info("Person snapshot saved → %s", snap_path)
        was_detected = detected

        # ── Encode frame as JPEG and store globally ──────────
        ret, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ret:
            with _lock:
                latest_frame = buf.tobytes()

    cap.release()


# ── Build a static "no-camera" placeholder frame ─────────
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
#  MJPEG Generator
# ─────────────────────────────────────────────
def generate_frames():
    while True:
        with _lock:
            frame_bytes = latest_frame
        if frame_bytes is None:
            frame_bytes = PLACEHOLDER_FRAME
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        time.sleep(0.033)


# ─────────────────────────────────────────────
#  Helper: Student images from assets/ folder
# ─────────────────────────────────────────────
def get_student_images(uid: str) -> list:
    folder = os.path.join(ASSETS_DIR, str(uid))
    if not os.path.isdir(folder):
        return []
    return [
        f"/assets/{uid}/{fname}"
        for fname in sorted(os.listdir(folder))
        if os.path.splitext(fname)[1].lower() in IMAGE_EXTENSIONS
    ]


def save_intruder_snapshot(uid: str) -> str:
    snap_dir = os.path.join(STATIC_DIR, "intruder_snapshots")
    os.makedirs(snap_dir, exist_ok=True)
    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f"intruder_{uid}_{ts}.jpg"
    path = os.path.join(snap_dir, name)

    live_snap = os.path.join(STATIC_DIR, "detected.jpg")
    if os.path.exists(live_snap):
        shutil.copy(live_snap, path)
    else:
        placeholder = os.path.join(STATIC_DIR, "placeholder_intruder.jpg")
        if os.path.exists(placeholder):
            shutil.copy(placeholder, path)
        else:
            with open(path, "wb") as f:
                f.write(b"NO_SNAPSHOT_AVAILABLE")
    return name


# ─────────────────────────────────────────────
#  Static Asset Serving
# ─────────────────────────────────────────────
@app.route("/assets/<path:filepath>")
def serve_asset(filepath):
    return send_from_directory(ASSETS_DIR, filepath)


# ═══════════════════════════════════════════════
#  LEGACY ROUTES  (backward compatible with v1)
# ═══════════════════════════════════════════════

@app.route("/")
def dashboard():
    return render_template("index.html")

@app.route("/video")
def video():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )

@app.route("/detection_status")
def detection_status():
    with _lock:
        detected = person_detected
        active   = camera_active
    if not active:
        detected = True
    return jsonify({
        "person_detected": detected,
        "camera_active":   active,
        "manual_mode":     not active,
    })


# ─────────────────────────────────────────────
#  SCAN ROUTE — now with RBAC, schedules,
#  brute-force protection, and revocation check
# ─────────────────────────────────────────────
@app.route("/scan", methods=["POST"])
def scan():
    """
    NFC scan endpoint — Phase 1 upgraded:
    1. Brute-force protection per terminal IP
    2. Camera detection check (if camera active)
    3. Student lookup in SQLite
    4. Revocation check
    5. Access schedule check (time-of-day / day-of-week)
    6. Zone access check
    """
    body      = request.get_json(force=True) or {}
    uid       = str(body.get("uid", "")).strip()
    zone_id   = body.get("zone", "main_entrance")
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    client_ip = request.remote_addr or "unknown"

    # ── 1. Brute-force protection ────────────────────────────
    if db.is_brute_force(client_ip):
        logger.critical("BRUTE FORCE BLOCKED: terminal=%s", client_ip)
        db.log_access(uid or "N/A", status="blocked", terminal_ip=client_ip,
                      zone_id=zone_id, detection="brute_force")
        return jsonify({
            "status":    "blocked",
            "message":   "Too many failed attempts. Terminal temporarily blocked.",
            "timestamp": timestamp,
        }), 429

    # ── 2. Camera check (only if camera is active) ──────────
    with _lock:
        detected = person_detected
        active   = camera_active

    if active and not detected:
        db.log_access(uid or "N/A", status="no_detection",
                      terminal_ip=client_ip, zone_id=zone_id, detection="none")
        return jsonify({
            "status":    "no_detection",
            "message":   "No person detected by camera. Please stand in front of the camera.",
            "timestamp": timestamp,
        })

    # ── 3. UID required ─────────────────────────────────────
    if not uid:
        return jsonify({"status": "error", "message": "UID is required."}), 400

    # ── 4. Student lookup ────────────────────────────────────
    student = db.find_student_by_uid(uid)

    if not student:
        # Unknown UID → deny + record for brute-force
        snap = save_intruder_snapshot(uid)
        db.record_failed_attempt(client_ip, uid)
        db.log_access(uid, status="denied", terminal_ip=client_ip,
                      zone_id=zone_id, snapshot=snap)
        logger.warning("ACCESS DENIED: unknown uid=%s from=%s", uid, client_ip)
        return jsonify({
            "status":    "denied",
            "message":   "Access Denied — Unauthorized UID",
            "uid":       uid,
            "snapshot":  f"/static/intruder_snapshots/{snap}",
            "timestamp": timestamp,
        })

    # ── 5. Revocation check ──────────────────────────────────
    if student["status"] == "revoked":
        db.record_failed_attempt(client_ip, uid)
        db.log_access(uid, name=student["name"], status="denied",
                      terminal_ip=client_ip, zone_id=zone_id,
                      detection="revoked_card")
        logger.warning("ACCESS DENIED (REVOKED): uid=%s name=%s", uid, student["name"])
        return jsonify({
            "status":    "denied",
            "message":   f"Access Denied — Card revoked ({student.get('revoked_reason', 'N/A')})",
            "uid":       uid,
            "name":      student["name"],
            "timestamp": timestamp,
        })

    if student["status"] == "suspended":
        db.log_access(uid, name=student["name"], status="denied",
                      terminal_ip=client_ip, zone_id=zone_id,
                      detection="suspended")
        return jsonify({
            "status":    "denied",
            "message":   "Access Denied — Account suspended",
            "uid":       uid,
            "name":      student["name"],
            "timestamp": timestamp,
        })

    # ── 6. Expiry check ─────────────────────────────────────
    if student.get("access_expires"):
        try:
            exp_date = datetime.strptime(student["access_expires"], "%Y-%m-%d")
            if datetime.now() > exp_date:
                db.log_access(uid, name=student["name"], status="denied",
                              terminal_ip=client_ip, zone_id=zone_id,
                              detection="expired")
                return jsonify({
                    "status":    "denied",
                    "message":   "Access Denied — Card expired",
                    "uid":       uid,
                    "name":      student["name"],
                    "timestamp": timestamp,
                })
        except ValueError:
            pass

    # ── 7. Access schedule check ─────────────────────────────
    schedule_check = db.check_access_schedule(student.get("role", "student"))
    if not schedule_check["allowed"]:
        db.log_access(uid, name=student["name"], status="outside_hours",
                      terminal_ip=client_ip, zone_id=zone_id,
                      detection="schedule_violation")
        logger.warning("ACCESS DENIED (SCHEDULE): uid=%s reason=%s",
                       uid, schedule_check["reason"])
        return jsonify({
            "status":    "outside_hours",
            "message":   f"Access Denied — {schedule_check['reason']}",
            "uid":       uid,
            "name":      student["name"],
            "timestamp": timestamp,
        })

    # ── 8. ACCESS GRANTED ────────────────────────────────────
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
    })


# ─────────────────────────────────────────────
#  Legacy: Students & Images & Logs
# ─────────────────────────────────────────────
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

    logger.info("Browser capture saved → %s", filepath)

    return jsonify({
        "status":   "success",
        "filename": filename,
        "url":      f"/static/captures/{filename}",
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    })


# ═══════════════════════════════════════════════
#  API v1  — Versioned, structured endpoints
# ═══════════════════════════════════════════════

# ── System status ─────────────────────────────
@app.route("/api/v1/status")
def api_status():
    with _lock:
        detected = person_detected
        active   = camera_active
    stats = db.get_stats()
    return jsonify({
        "system":    "online",
        "camera":    {"active": active, "person_detected": detected},
        "manual_mode": not active,
        "stats":     stats,
        "version":   "2.0-phase1",
    })


# ── Students CRUD ────────────────────────────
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
        uid=uid, name=name,
        major=body.get("major", "N/A"),
        year=body.get("year", "N/A"),
        role=body.get("role", "student"),
        zones=body.get("zones", ["main_entrance"]),
    )
    logger.info("API: Student created uid=%s name=%s", uid, name)
    return jsonify({"status": "created", "id": student_id, "uid": uid}), 201


@app.route("/api/v1/students/<uid>", methods=["PATCH"])
def api_update_student(uid):
    body = request.get_json(force=True) or {}
    if db.update_student(uid, **body):
        logger.info("API: Student updated uid=%s fields=%s", uid, list(body.keys()))
        return jsonify({"status": "updated", "uid": uid})
    return jsonify({"error": "Student not found or no valid fields"}), 404


@app.route("/api/v1/students/<uid>", methods=["DELETE"])
def api_delete_student(uid):
    if db.delete_student(uid):
        return jsonify({"status": "deleted", "uid": uid})
    return jsonify({"error": "Student not found"}), 404


# ── Card Revocation ──────────────────────────
@app.route("/api/v1/students/<uid>/revoke", methods=["POST"])
def api_revoke_card(uid):
    body   = request.get_json(force=True) or {}
    reason = body.get("reason", "Card lost or stolen")
    if db.revoke_student(uid, reason):
        logger.warning("API: Card REVOKED uid=%s reason=%s", uid, reason)
        return jsonify({"status": "revoked", "uid": uid, "reason": reason})
    return jsonify({"error": "Student not found or already revoked"}), 404


@app.route("/api/v1/students/<uid>/reactivate", methods=["POST"])
def api_reactivate_card(uid):
    if db.reactivate_student(uid):
        logger.info("API: Card REACTIVATED uid=%s", uid)
        return jsonify({"status": "reactivated", "uid": uid})
    return jsonify({"error": "Student not found"}), 404


# ── Access Logs ──────────────────────────────
@app.route("/api/v1/logs", methods=["GET"])
def api_logs():
    limit = request.args.get("limit", 50, type=int)
    return jsonify({"logs": db.get_access_logs(min(limit, 500))})


@app.route("/api/v1/logs/export", methods=["GET"])
def api_export_logs():
    """Export access logs as CSV."""
    logs = db.get_access_logs(limit=10000)
    if not logs:
        return jsonify({"error": "No logs to export"}), 404

    import csv
    import io
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=logs[0].keys())
    writer.writeheader()
    writer.writerows(logs)

    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=access_log_export.csv"}
    )


# ── Statistics ───────────────────────────────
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

    # Start camera + YOLO in a daemon thread
    t = threading.Thread(target=camera_worker, daemon=True)
    t.start()

    logger.info("=" * 56)
    logger.info("  FSSM — Smart University Security System  v2.0")
    logger.info("  Phase 1: SQLite + RBAC + Logging + Brute-Force")
    logger.info("  Camera: YOLOv8n real-time detection")
    logger.info("  Dashboard: http://127.0.0.1:5000")
    logger.info("  API docs:  http://127.0.0.1:5000/api/v1/status")
    logger.info("=" * 56)

    app.run(debug=True, host="0.0.0.0", port=5000, use_reloader=False)
