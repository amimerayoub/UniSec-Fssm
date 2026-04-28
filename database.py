"""
============================================================
  UniSec FSSM v5.0 — Database Module (SQLite)
  ─────────────────────────────────────────────
  Upgrades over v4:
   • CNE field added (unique, indexed)
   • Email field added
   • Year / semester field
   • Face embedding quality score stored per student
   • Self-learning feedback log table
   • find_student_by_cne() added
   • get_students_needing_retraining() added
   • Export to JSON/CSV helpers
============================================================
"""

from __future__ import annotations

import csv
import json
import os
import sqlite3
from datetime import datetime, timedelta
from typing import Any

BASE_DIR             = os.path.dirname(os.path.abspath(__file__))
DB_PATH              = os.path.join(BASE_DIR, "unisec.db")
STUDENTS_JSON_PATH   = os.path.join(BASE_DIR, "students.json")
DEFAULT_ADMIN_HASH   = (
    "scrypt:32768:8:1$FVOJAuuyhxKPPOY8$"
    "3e6d448c19a19c66b451b47516acd1d5970a66a6b52fcd50496d914f91ae5a713b323a67250f7600cb15f0d9858e309f94d521d699bc6ca1f63bb281021bebaa"
)

_students_cache: dict[str, dict[str, Any]] = {}


# ─────────────────────────────────────────────
#  Connection
# ─────────────────────────────────────────────
def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def _row_to_student(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    data = dict(row)
    try:
        data["zones"] = json.loads(data.get("zones") or "[]")
    except json.JSONDecodeError:
        data["zones"] = []
    return data


# ─────────────────────────────────────────────
#  Schema
# ─────────────────────────────────────────────
def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    return {str(row["name"]) for row in rows}


def _ensure_column(conn: sqlite3.Connection, table: str, name: str, ddl: str) -> None:
    if name not in _table_columns(conn, table):
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {ddl}")


def _migrate_schema(conn: sqlite3.Connection) -> None:
    """Upgrade old UniSec SQLite databases without deleting existing data."""
    for name, ddl in {
        "cne": "cne TEXT",
        "email": "email TEXT DEFAULT ''",
        "face_quality": "face_quality REAL DEFAULT 0.0",
        "capture_count": "capture_count INTEGER DEFAULT 0",
        "last_seen": "last_seen TEXT",
    }.items():
        _ensure_column(conn, "students", name, ddl)

    for name, ddl in {
        "confidence": "confidence REAL DEFAULT 0.0",
        "method": "method TEXT DEFAULT 'nfc'",
    }.items():
        _ensure_column(conn, "access_logs", name, ddl)

    conn.executescript("""
        CREATE UNIQUE INDEX IF NOT EXISTS idx_uid ON students(uid);
        CREATE UNIQUE INDEX IF NOT EXISTS idx_cne ON students(cne) WHERE cne IS NOT NULL AND cne != '';
        CREATE INDEX IF NOT EXISTS idx_log_uid ON access_logs(uid);
        CREATE INDEX IF NOT EXISTS idx_log_ts ON access_logs(timestamp DESC);
        CREATE INDEX IF NOT EXISTS idx_attendance_day ON attendance(day);
        CREATE INDEX IF NOT EXISTS idx_attendance_uid_day ON attendance(uid, day);
        CREATE INDEX IF NOT EXISTS idx_detection_ts ON detection_logs(timestamp DESC);
        CREATE INDEX IF NOT EXISTS idx_detection_uid ON detection_logs(uid);
        CREATE INDEX IF NOT EXISTS idx_alerts_created ON alerts(created_at DESC);
        CREATE INDEX IF NOT EXISTS idx_admin_audit_ts ON admin_audit_logs(timestamp DESC);
    """)


def init_db() -> None:
    with _conn() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS students (
                id               INTEGER PRIMARY KEY AUTOINCREMENT,
                uid              TEXT    NOT NULL UNIQUE,
                name             TEXT    NOT NULL,
                cne              TEXT    UNIQUE,
                email            TEXT    DEFAULT '',
                major            TEXT    DEFAULT 'N/A',
                year             TEXT    DEFAULT 'N/A',
                role             TEXT    DEFAULT 'student',
                zones            TEXT    DEFAULT '[]',
                status           TEXT    DEFAULT 'active',
                revoked_reason   TEXT,
                access_expires   TEXT,
                face_quality     REAL    DEFAULT 0.0,
                capture_count    INTEGER DEFAULT 0,
                last_seen        TEXT,
                created_at       TEXT    DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS access_logs (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                uid          TEXT    NOT NULL,
                name         TEXT,
                status       TEXT    NOT NULL,
                terminal_ip  TEXT,
                zone_id      TEXT,
                detection    TEXT,
                confidence   REAL    DEFAULT 0.0,
                method       TEXT    DEFAULT 'nfc',
                snapshot     TEXT,
                timestamp    TEXT    DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS failed_attempts (
                id        INTEGER PRIMARY KEY AUTOINCREMENT,
                ip        TEXT    NOT NULL,
                uid       TEXT,
                timestamp TEXT    DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS self_learning_log (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                uid          TEXT    NOT NULL,
                trigger      TEXT,
                images_added INTEGER DEFAULT 0,
                old_quality  REAL    DEFAULT 0.0,
                new_quality  REAL    DEFAULT 0.0,
                timestamp    TEXT    DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS camera_config (
                id        INTEGER PRIMARY KEY AUTOINCREMENT,
                cam_id    TEXT    UNIQUE NOT NULL,
                label     TEXT,
                source    TEXT    NOT NULL,
                type      TEXT    DEFAULT 'usb',
                active    INTEGER DEFAULT 1,
                added_at  TEXT    DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS system_config (
                key   TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS admin_users (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                username      TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                role          TEXT DEFAULT 'admin',
                last_login    TEXT,
                created_at    TEXT DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS attendance (
                id               INTEGER PRIMARY KEY AUTOINCREMENT,
                uid              TEXT NOT NULL,
                name             TEXT,
                day              TEXT NOT NULL,
                first_entry_time TEXT NOT NULL,
                last_seen_time   TEXT NOT NULL,
                presence_count   INTEGER DEFAULT 1,
                camera_id        TEXT,
                camera_source    TEXT,
                UNIQUE(uid, day)
            );

            CREATE TABLE IF NOT EXISTS detection_logs (
                id             INTEGER PRIMARY KEY AUTOINCREMENT,
                uid            TEXT,
                name           TEXT,
                camera_id      TEXT,
                camera_source  TEXT,
                detection_type TEXT NOT NULL,
                confidence     REAL DEFAULT 0.0,
                status         TEXT DEFAULT 'detected',
                snapshot       TEXT,
                timestamp      TEXT DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS alerts (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                type          TEXT NOT NULL,
                severity      TEXT DEFAULT 'medium',
                message       TEXT NOT NULL,
                camera_id     TEXT,
                snapshot      TEXT,
                status        TEXT DEFAULT 'open',
                created_at    TEXT DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS admin_audit_logs (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                username   TEXT,
                action     TEXT NOT NULL,
                target     TEXT,
                detail     TEXT,
                ip         TEXT,
                timestamp  TEXT DEFAULT CURRENT_TIMESTAMP
            );
        """)
        _migrate_schema(conn)

        # Default system config
        defaults = [
            ("face_confidence_threshold", "0.60"),
            ("reid_confidence_threshold", "0.70"),
            ("intruder_frames_threshold", "15"),
            ("telegram_enabled",         "false"),
            ("self_learning_enabled",    "true"),
            ("nfc_required",             "false"),
        ]
        for key, val in defaults:
            conn.execute(
                "INSERT OR IGNORE INTO system_config (key, value) VALUES (?, ?)",
                (key, val)
            )
        conn.execute(
            """INSERT OR IGNORE INTO admin_users (username, password_hash, role)
               VALUES ('admin', ?, 'admin')""",
            (DEFAULT_ADMIN_HASH,),
        )
        conn.commit()

    _seed_from_json()


def _seed_from_json() -> None:
    """Seed students from students.json if DB is empty."""
    if not os.path.exists(STUDENTS_JSON_PATH):
        return
    with _conn() as conn:
        count = conn.execute("SELECT COUNT(*) FROM students").fetchone()[0]
        if count > 0:
            return
    try:
        with open(STUDENTS_JSON_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        records = data.get("students", []) if isinstance(data, dict) else data
        for s in records:
            uid = str(s.get("uid", "")).strip()
            if uid:
                try:
                    add_student(
                        uid=uid,
                        name=s.get("name", uid),
                        major=s.get("major", "N/A"),
                        year=s.get("year", "N/A"),
                        cne=s.get("cne", ""),
                        email=s.get("email", ""),
                    )
                except Exception:
                    pass
    except Exception:
        pass


# ─────────────────────────────────────────────
#  Student CRUD
# ─────────────────────────────────────────────
def find_student_by_uid(uid: str) -> dict[str, Any] | None:
    with _conn() as conn:
        row = conn.execute(
            "SELECT * FROM students WHERE uid = ? LIMIT 1", (str(uid),)
        ).fetchone()
    return _row_to_student(row)


def find_student_by_cne(cne: str) -> dict[str, Any] | None:
    """Find student by CNE (unique Moroccan student code)."""
    with _conn() as conn:
        row = conn.execute(
            "SELECT * FROM students WHERE cne = ? LIMIT 1", (cne.upper(),)
        ).fetchone()
    return _row_to_student(row)


def get_all_students(include_revoked: bool = False) -> list[dict[str, Any]]:
    with _conn() as conn:
        if include_revoked:
            rows = conn.execute("SELECT * FROM students ORDER BY name COLLATE NOCASE").fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM students WHERE status != 'graduated' ORDER BY name COLLATE NOCASE"
            ).fetchall()
    return [_row_to_student(r) for r in rows if r is not None]


def add_student(
    uid: str,
    name: str,
    major: str = "N/A",
    year: str = "N/A",
    role: str = "student",
    cne: str = "",
    email: str = "",
    zones: list[str] | None = None,
) -> int:
    zones = zones or ["main_entrance"]
    with _conn() as conn:
        cur = conn.execute(
            """INSERT INTO students
               (uid, name, cne, email, major, year, role, zones, status)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'active')""",
            (str(uid), name, cne.upper() if cne else None,
             email.lower() if email else "",
             major, year, role, json.dumps(zones)),
        )
        conn.commit()
        return int(cur.lastrowid)


def update_student(uid: str, **fields: Any) -> bool:
    allowed = {
        "name", "cne", "email", "major", "year", "role",
        "zones", "status", "access_expires", "revoked_reason",
        "face_quality", "capture_count", "last_seen",
    }
    updates = {}
    for key, value in fields.items():
        if key in allowed:
            updates[key] = value

    if not updates:
        return False

    if "zones" in updates and isinstance(updates["zones"], list):
        updates["zones"] = json.dumps(updates["zones"])

    assignments = ", ".join(f"{k} = ?" for k in updates)
    values = list(updates.values()) + [str(uid)]

    with _conn() as conn:
        cur = conn.execute(f"UPDATE students SET {assignments} WHERE uid = ?", values)
        conn.commit()
        return cur.rowcount > 0


def update_face_quality(uid: str, quality: float, capture_count: int) -> None:
    """Update face quality score and capture count after training."""
    update_student(uid, face_quality=round(quality, 3), capture_count=capture_count)


def delete_student(uid: str) -> bool:
    with _conn() as conn:
        cur = conn.execute("DELETE FROM students WHERE uid = ?", (str(uid),))
        conn.commit()
        return cur.rowcount > 0


def revoke_student(uid: str, reason: str = "Manual revocation") -> bool:
    with _conn() as conn:
        cur = conn.execute(
            "UPDATE students SET status='revoked', revoked_reason=? WHERE uid=? AND status='active'",
            (reason, str(uid)),
        )
        conn.commit()
        return cur.rowcount > 0


def reactivate_student(uid: str) -> bool:
    with _conn() as conn:
        cur = conn.execute(
            "UPDATE students SET status='active', revoked_reason=NULL WHERE uid=?",
            (str(uid),),
        )
        conn.commit()
        return cur.rowcount > 0


def get_students_needing_retraining(min_captures: int = 5,
                                     min_quality: float = 0.6) -> list[dict]:
    """Return students whose face quality is below threshold."""
    with _conn() as conn:
        rows = conn.execute(
            """SELECT * FROM students
               WHERE status='active'
               AND (capture_count < ? OR face_quality < ?)
               ORDER BY face_quality ASC""",
            (min_captures, min_quality),
        ).fetchall()
    return [_row_to_student(r) for r in rows if r is not None]


# ─────────────────────────────────────────────
#  Access logging
# ─────────────────────────────────────────────
def log_access(
    uid: str,
    name: str | None = None,
    status: str = "unknown",
    terminal_ip: str | None = None,
    zone_id: str | None = None,
    detection: str | None = None,
    confidence: float = 0.0,
    method: str = "nfc",
    snapshot: str | None = None,
) -> None:
    with _conn() as conn:
        conn.execute(
            """INSERT INTO access_logs
               (uid, name, status, terminal_ip, zone_id, detection, confidence, method, snapshot)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (uid, name, status, terminal_ip, zone_id,
             detection, confidence, method, snapshot),
        )
        # Update last_seen
        conn.execute(
            "UPDATE students SET last_seen=? WHERE uid=?",
            (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), str(uid)),
        )
        conn.commit()


def get_access_logs(limit: int = 50, uid: str | None = None) -> list[dict]:
    limit = max(1, min(int(limit), 10_000))
    with _conn() as conn:
        if uid:
            rows = conn.execute(
                "SELECT * FROM access_logs WHERE uid=? ORDER BY id DESC LIMIT ?",
                (str(uid), limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM access_logs ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
    return [dict(r) for r in rows]


def get_student_access_history(uid: str, limit: int = 20) -> list[dict]:
    return get_access_logs(limit=limit, uid=uid)


# ─────────────────────────────────────────────
#  Self-learning log
# ─────────────────────────────────────────────
def get_admin_user(username: str) -> dict[str, Any] | None:
    with _conn() as conn:
        row = conn.execute(
            "SELECT * FROM admin_users WHERE username=? LIMIT 1",
            (username,),
        ).fetchone()
    return dict(row) if row else None


def set_admin_last_login(username: str) -> None:
    with _conn() as conn:
        conn.execute(
            "UPDATE admin_users SET last_login=? WHERE username=?",
            (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), username),
        )
        conn.commit()


def log_admin_action(username: str, action: str, target: str = "",
                     detail: str = "", ip: str = "") -> None:
    with _conn() as conn:
        conn.execute(
            """INSERT INTO admin_audit_logs (username, action, target, detail, ip)
               VALUES (?, ?, ?, ?, ?)""",
            (username, action, target, detail, ip),
        )
        conn.commit()


def record_detection(
    uid: str | None,
    name: str | None,
    camera_id: str | None,
    camera_source: str | None,
    detection_type: str,
    confidence: float = 0.0,
    status: str = "detected",
    snapshot: str | None = None,
) -> None:
    with _conn() as conn:
        conn.execute(
            """INSERT INTO detection_logs
               (uid, name, camera_id, camera_source, detection_type, confidence, status, snapshot)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (uid, name, camera_id, camera_source, detection_type,
             float(confidence or 0.0), status, snapshot),
        )
        conn.commit()


def mark_attendance(
    uid: str,
    name: str | None,
    camera_id: str | None = None,
    camera_source: str | None = None,
    cooldown_seconds: int = 120,
) -> dict[str, Any]:
    now = datetime.now()
    now_s = now.strftime("%Y-%m-%d %H:%M:%S")
    day = now.strftime("%Y-%m-%d")

    with _conn() as conn:
        row = conn.execute(
            "SELECT * FROM attendance WHERE uid=? AND day=? LIMIT 1",
            (str(uid), day),
        ).fetchone()
        if row is None:
            conn.execute(
                """INSERT INTO attendance
                   (uid, name, day, first_entry_time, last_seen_time,
                    presence_count, camera_id, camera_source)
                   VALUES (?, ?, ?, ?, ?, 1, ?, ?)""",
                (str(uid), name, day, now_s, now_s, camera_id, camera_source),
            )
        else:
            last_seen = row["last_seen_time"]
            should_count = True
            try:
                last_dt = datetime.strptime(last_seen, "%Y-%m-%d %H:%M:%S")
                should_count = (now - last_dt).total_seconds() >= cooldown_seconds
            except (TypeError, ValueError):
                should_count = True
            conn.execute(
                """UPDATE attendance
                   SET name=COALESCE(?, name),
                       last_seen_time=?,
                       presence_count=presence_count + ?,
                       camera_id=?,
                       camera_source=?
                   WHERE uid=? AND day=?""",
                (name, now_s, 1 if should_count else 0,
                 camera_id, camera_source, str(uid), day),
            )
        conn.execute(
            "UPDATE students SET last_seen=? WHERE uid=?",
            (now_s, str(uid)),
        )
        conn.commit()
        updated = conn.execute(
            "SELECT * FROM attendance WHERE uid=? AND day=? LIMIT 1",
            (str(uid), day),
        ).fetchone()
    return dict(updated) if updated else {}


def create_alert(alert_type: str, message: str, severity: str = "medium",
                 camera_id: str | None = None, snapshot: str | None = None) -> None:
    with _conn() as conn:
        conn.execute(
            """INSERT INTO alerts (type, severity, message, camera_id, snapshot)
               VALUES (?, ?, ?, ?, ?)""",
            (alert_type, severity, message, camera_id, snapshot),
        )
        conn.commit()


def get_detection_logs(limit: int = 100) -> list[dict]:
    limit = max(1, min(int(limit), 10_000))
    with _conn() as conn:
        rows = conn.execute(
            "SELECT * FROM detection_logs ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def get_alerts(limit: int = 100) -> list[dict]:
    limit = max(1, min(int(limit), 10_000))
    with _conn() as conn:
        rows = conn.execute(
            "SELECT * FROM alerts ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def get_attendance(day: str | None = None, limit: int = 500) -> list[dict]:
    day = day or datetime.now().strftime("%Y-%m-%d")
    with _conn() as conn:
        rows = conn.execute(
            """SELECT a.*, s.major, s.cne
               FROM attendance a
               LEFT JOIN students s ON s.uid = a.uid
               WHERE a.day=?
               ORDER BY a.last_seen_time DESC
               LIMIT ?""",
            (day, max(1, min(int(limit), 10_000))),
        ).fetchall()
    return [dict(r) for r in rows]


def get_dashboard_stats() -> dict[str, Any]:
    today = datetime.now().strftime("%Y-%m-%d")
    with _conn() as conn:
        total_users = conn.execute("SELECT COUNT(*) FROM students").fetchone()[0]
        present_today = conn.execute(
            "SELECT COUNT(DISTINCT uid) FROM attendance WHERE day=?",
            (today,),
        ).fetchone()[0]
        unknown_today = conn.execute(
            """SELECT COUNT(*) FROM detection_logs
               WHERE detection_type='unknown' AND date(timestamp)=?""",
            (today,),
        ).fetchone()[0]
        alerts_today = conn.execute(
            "SELECT COUNT(*) FROM alerts WHERE date(created_at)=?",
            (today,),
        ).fetchone()[0]
        detections_today = conn.execute(
            "SELECT COUNT(*) FROM detection_logs WHERE date(timestamp)=?",
            (today,),
        ).fetchone()[0]
    return {
        "registered_users": int(total_users),
        "present_today": int(present_today),
        "unknown_detections_today": int(unknown_today),
        "alerts_today": int(alerts_today),
        "detections_today": int(detections_today),
    }


def get_attendance_per_day(days: int = 14) -> list[dict]:
    with _conn() as conn:
        rows = conn.execute(
            """SELECT day, COUNT(DISTINCT uid) AS users_present,
                      COALESCE(SUM(presence_count), 0) AS total_presence
               FROM attendance
               GROUP BY day
               ORDER BY day DESC
               LIMIT ?""",
            (max(1, min(int(days), 365)),),
        ).fetchall()
    return [dict(r) for r in reversed(rows)]


def get_most_active_users(limit: int = 10) -> list[dict]:
    with _conn() as conn:
        rows = conn.execute(
            """SELECT uid, COALESCE(MAX(name), uid) AS name,
                      COALESCE(SUM(presence_count), 0) AS presence_count,
                      COUNT(DISTINCT day) AS days_present
               FROM attendance
               GROUP BY uid
               ORDER BY presence_count DESC
               LIMIT ?""",
            (max(1, min(int(limit), 100)),),
        ).fetchall()
    return [dict(r) for r in rows]


def get_detection_frequency(hours: int = 24) -> list[dict]:
    with _conn() as conn:
        rows = conn.execute(
            """SELECT strftime('%Y-%m-%d %H:00', timestamp) AS hour,
                      COUNT(*) AS detections
               FROM detection_logs
               WHERE timestamp >= datetime('now', ?)
               GROUP BY hour
               ORDER BY hour ASC""",
            (f"-{max(1, min(int(hours), 24 * 31))} hours",),
        ).fetchall()
    return [dict(r) for r in rows]


def log_self_learning(uid: str, trigger: str, images_added: int,
                       old_quality: float, new_quality: float) -> None:
    with _conn() as conn:
        conn.execute(
            """INSERT INTO self_learning_log
               (uid, trigger, images_added, old_quality, new_quality)
               VALUES (?, ?, ?, ?, ?)""",
            (uid, trigger, images_added,
             round(old_quality, 3), round(new_quality, 3)),
        )
        conn.commit()


def get_self_learning_log(limit: int = 50) -> list[dict]:
    with _conn() as conn:
        rows = conn.execute(
            "SELECT * FROM self_learning_log ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]


# ─────────────────────────────────────────────
#  Brute force
# ─────────────────────────────────────────────
def record_failed_attempt(ip: str, uid: str | None = None) -> None:
    with _conn() as conn:
        conn.execute("INSERT INTO failed_attempts (ip, uid) VALUES (?,?)", (ip, uid))
        conn.commit()


def is_brute_force(ip: str, max_attempts: int = 5, window_minutes: int = 5) -> bool:
    cutoff = (datetime.now() - timedelta(minutes=window_minutes)).strftime("%Y-%m-%d %H:%M:%S")
    with _conn() as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS c FROM failed_attempts WHERE ip=? AND timestamp>=?",
            (ip, cutoff),
        ).fetchone()
    return int(row["c"] if row else 0) >= max_attempts


# ─────────────────────────────────────────────
#  System config
# ─────────────────────────────────────────────
def get_config(key: str, default: str = "") -> str:
    with _conn() as conn:
        row = conn.execute(
            "SELECT value FROM system_config WHERE key=?", (key,)
        ).fetchone()
    return row["value"] if row else default


def set_config(key: str, value: str) -> None:
    with _conn() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO system_config (key, value) VALUES (?,?)",
            (key, str(value)),
        )
        conn.commit()


def get_all_config() -> dict[str, str]:
    with _conn() as conn:
        rows = conn.execute("SELECT key, value FROM system_config").fetchall()
    return {r["key"]: r["value"] for r in rows}


# ─────────────────────────────────────────────
#  Access schedule
# ─────────────────────────────────────────────
def check_access_schedule(role: str) -> dict[str, Any]:
    hour = datetime.now().hour
    policy = {
        "student":   (7, 22),
        "teacher":   (6, 23),
        "staff":     (0, 24),
        "admin":     (0, 24),
        "visitor":   (9, 18),
    }
    start, end = policy.get((role or "student").lower(), (7, 22))
    if start <= hour < end:
        return {"allowed": True, "reason": "Within schedule"}
    return {
        "allowed": False,
        "reason": f"Access only from {start:02d}:00 to {end:02d}:00",
    }


# ─────────────────────────────────────────────
#  Statistics
# ─────────────────────────────────────────────
def get_stats() -> dict[str, Any]:
    today = datetime.now().strftime("%Y-%m-%d")
    with _conn() as conn:
        total    = conn.execute("SELECT COUNT(*) FROM students").fetchone()[0]
        active   = conn.execute("SELECT COUNT(*) FROM students WHERE status='active'").fetchone()[0]
        revoked  = conn.execute("SELECT COUNT(*) FROM students WHERE status='revoked'").fetchone()[0]
        logs     = conn.execute("SELECT COUNT(*) FROM access_logs").fetchone()[0]
        granted  = conn.execute(
            "SELECT COUNT(*) FROM access_logs WHERE status='granted' AND date(timestamp)=?",
            (today,)
        ).fetchone()[0]
        denied   = conn.execute(
            "SELECT COUNT(*) FROM access_logs WHERE status IN ('denied','blocked') AND date(timestamp)=?",
            (today,)
        ).fetchone()[0]
        no_cap   = conn.execute(
            "SELECT COUNT(*) FROM students WHERE status='active' AND capture_count=0"
        ).fetchone()[0]
        avg_qual = conn.execute(
            "SELECT AVG(face_quality) FROM students WHERE status='active' AND capture_count > 0"
        ).fetchone()[0] or 0.0

    return {
        "total_students":       int(total),
        "active_students":      int(active),
        "revoked_students":     int(revoked),
        "no_capture_students":  int(no_cap),
        "avg_face_quality":     round(float(avg_qual), 3),
        "total_logs":           int(logs),
        "granted_today":        int(granted),
        "denied_today":         int(denied),
    }


# ─────────────────────────────────────────────
#  Export
# ─────────────────────────────────────────────
def export_students_csv(output_path: str) -> int:
    """Export all students to CSV. Returns row count."""
    students = get_all_students(include_revoked=True)
    if not students:
        return 0
    fieldnames = [k for k in students[0].keys() if k not in ("zones",)]
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(students)
    return len(students)


def export_students_json(output_path: str) -> int:
    students = get_all_students(include_revoked=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"students": students, "exported_at": datetime.now().isoformat()},
                  f, indent=2, ensure_ascii=False)
    return len(students)


# ─────────────────────────────────────────────
#  Legacy compatibility
# ─────────────────────────────────────────────
def load_students(file_path: str = STUDENTS_JSON_PATH,
                  force_reload: bool = False) -> dict[str, dict[str, Any]]:
    """Legacy: load students map from JSON or DB."""
    global _students_cache
    if _students_cache and not force_reload:
        return _students_cache
    result = {}
    for s in get_all_students():
        uid = str(s.get("uid", "")).strip()
        if uid:
            result[uid] = s
    _students_cache = result
    return result


def get_name_from_uid(uid: str, default: str | None = None) -> str:
    student = load_students().get(str(uid))
    if student:
        name = str(student.get("name", "")).strip()
        if name:
            return name
    return default if default is not None else str(uid)
