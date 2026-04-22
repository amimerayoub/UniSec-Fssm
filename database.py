"""
============================================================
  FSSM — Database Module (SQLite)
  Phase 1 upgrade: replaces JSON flat-file with indexed
  relational database for students, access logs, zones,
  roles, and revocations.
============================================================
"""

import os
import json
import sqlite3
import hashlib
import logging
from datetime import datetime
from contextlib import contextmanager

logger = logging.getLogger("unisec.database")

# ─────────────────────────────────────────────
#  Configuration
# ─────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_FILE  = os.path.join(BASE_DIR, "unisec.db")
JSON_SEED = os.path.join(BASE_DIR, "students.json")


# ─────────────────────────────────────────────
#  Connection helper (thread-safe)
# ─────────────────────────────────────────────
@contextmanager
def get_db():
    """Yield a SQLite connection with row_factory=Row."""
    conn = sqlite3.connect(DB_FILE, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")      # better concurrency
    conn.execute("PRAGMA foreign_keys=ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# ─────────────────────────────────────────────
#  Schema creation
# ─────────────────────────────────────────────
SCHEMA_SQL = """
-- Students table ────────────────────────────
CREATE TABLE IF NOT EXISTS students (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    uid          TEXT    UNIQUE NOT NULL,
    name         TEXT    NOT NULL,
    major        TEXT    DEFAULT 'N/A',
    year         TEXT    DEFAULT 'N/A',
    role         TEXT    DEFAULT 'student'
                         CHECK(role IN ('student','researcher','staff','admin','visitor')),
    status       TEXT    DEFAULT 'active'
                         CHECK(status IN ('active','suspended','revoked','graduated')),
    access_expires TEXT  DEFAULT NULL,        -- ISO date or NULL for no expiry
    phone        TEXT    DEFAULT NULL,
    revoked_at   TEXT    DEFAULT NULL,
    revoked_reason TEXT  DEFAULT NULL,
    created_at   TEXT    DEFAULT (datetime('now','localtime')),
    updated_at   TEXT    DEFAULT (datetime('now','localtime'))
);

CREATE INDEX IF NOT EXISTS idx_students_uid    ON students(uid);
CREATE INDEX IF NOT EXISTS idx_students_status ON students(status);

-- Access zones per student ──────────────────
CREATE TABLE IF NOT EXISTS access_zones (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id   INTEGER NOT NULL REFERENCES students(id) ON DELETE CASCADE,
    zone_id      TEXT    NOT NULL,
    allowed      INTEGER DEFAULT 1,
    UNIQUE(student_id, zone_id)
);

-- Access log (append-only audit trail) ──────
CREATE TABLE IF NOT EXISTS access_log (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    uid          TEXT    NOT NULL,
    name         TEXT    DEFAULT NULL,
    zone_id      TEXT    DEFAULT 'main_entrance',
    door_id      TEXT    DEFAULT 'door_1',
    status       TEXT    NOT NULL
                         CHECK(status IN ('granted','denied','no_detection','blocked','outside_hours')),
    detection    TEXT    DEFAULT NULL,
    snapshot     TEXT    DEFAULT NULL,
    terminal_ip  TEXT    DEFAULT NULL,
    timestamp    TEXT    DEFAULT (datetime('now','localtime'))
);

CREATE INDEX IF NOT EXISTS idx_log_uid  ON access_log(uid);
CREATE INDEX IF NOT EXISTS idx_log_ts   ON access_log(timestamp DESC);

-- Brute-force tracking ─────────────────────
CREATE TABLE IF NOT EXISTS brute_force_log (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    terminal_ip  TEXT    NOT NULL,
    uid_tried    TEXT    NOT NULL,
    timestamp    TEXT    DEFAULT (datetime('now','localtime'))
);

CREATE INDEX IF NOT EXISTS idx_bf_ip ON brute_force_log(terminal_ip, timestamp);

-- Admin users (for JWT auth — Phase 1 prep) ─
CREATE TABLE IF NOT EXISTS admins (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    username     TEXT    UNIQUE NOT NULL,
    password_hash TEXT   NOT NULL,
    role         TEXT    DEFAULT 'operator'
                         CHECK(role IN ('operator','supervisor','superadmin')),
    active       INTEGER DEFAULT 1,
    created_at   TEXT    DEFAULT (datetime('now','localtime'))
);

-- Access schedule per role ──────────────────
CREATE TABLE IF NOT EXISTS access_schedules (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    role         TEXT    UNIQUE NOT NULL,
    allowed_days TEXT    NOT NULL DEFAULT '0,1,2,3,4',  -- 0=Mon..6=Sun
    start_time   TEXT    NOT NULL DEFAULT '08:00',
    end_time     TEXT    NOT NULL DEFAULT '20:00'
);
"""


# ─────────────────────────────────────────────
#  Initialize database
# ─────────────────────────────────────────────
def init_db():
    """Create tables and seed initial data if DB is empty."""
    logger.info("Initializing SQLite database: %s", DB_FILE)

    with get_db() as conn:
        conn.executescript(SCHEMA_SQL)

        # Check if students already exist
        count = conn.execute("SELECT COUNT(*) FROM students").fetchone()[0]
        if count == 0:
            _seed_students(conn)
            _seed_schedules(conn)
            _seed_admin(conn)
            logger.info("Database seeded with initial data.")
        else:
            logger.info("Database already contains %d students.", count)


def _seed_students(conn):
    """Import students from the legacy JSON file."""
    if not os.path.exists(JSON_SEED):
        logger.warning("No students.json found — starting with empty DB.")
        return

    with open(JSON_SEED, "r", encoding="utf-8") as f:
        data = json.load(f)

    students = data.get("students", [])
    default_zones = ["main_entrance", "library", "cafeteria"]

    for s in students:
        conn.execute(
            """INSERT OR IGNORE INTO students (uid, name, major, year, role, status)
               VALUES (?, ?, ?, ?, 'student', 'active')""",
            (str(s["uid"]), s["name"], s.get("major", "N/A"), s.get("year", "N/A"))
        )
        student_id = conn.execute(
            "SELECT id FROM students WHERE uid=?", (str(s["uid"]),)
        ).fetchone()["id"]

        for zone in default_zones:
            conn.execute(
                "INSERT OR IGNORE INTO access_zones (student_id, zone_id) VALUES (?, ?)",
                (student_id, zone)
            )

    logger.info("Seeded %d students from students.json.", len(students))


def _seed_schedules(conn):
    """Insert default access schedules per role."""
    schedules = [
        ("student",    "0,1,2,3,4",       "08:00", "20:00"),
        ("researcher", "0,1,2,3,4",       "07:00", "22:00"),
        ("staff",      "0,1,2,3,4",       "07:00", "21:00"),
        ("admin",      "0,1,2,3,4,5,6",   "00:00", "23:59"),
        ("visitor",    "0,1,2,3,4",       "09:00", "17:00"),
    ]
    for role, days, start, end in schedules:
        conn.execute(
            "INSERT OR IGNORE INTO access_schedules (role, allowed_days, start_time, end_time) VALUES (?,?,?,?)",
            (role, days, start, end)
        )


def _seed_admin(conn):
    """Create default admin account (password: admin123 — change immediately!)."""
    pw_hash = hashlib.sha256("admin123".encode()).hexdigest()
    conn.execute(
        "INSERT OR IGNORE INTO admins (username, password_hash, role) VALUES (?,?,?)",
        ("admin", pw_hash, "superadmin")
    )
    logger.info("Default admin created: admin / admin123 (CHANGE THIS!)")


# ─────────────────────────────────────────────
#  Student CRUD
# ─────────────────────────────────────────────
def get_all_students():
    """Return all active students as list of dicts."""
    with get_db() as conn:
        rows = conn.execute(
            "SELECT * FROM students WHERE status != 'graduated' ORDER BY name"
        ).fetchall()
        return [dict(r) for r in rows]


def find_student_by_uid(uid: str):
    """Find a student by UID. Returns dict or None."""
    with get_db() as conn:
        row = conn.execute("SELECT * FROM students WHERE uid=?", (str(uid),)).fetchone()
        return dict(row) if row else None


def add_student(uid, name, major="N/A", year="N/A", role="student", zones=None):
    """Add a new student to the database."""
    with get_db() as conn:
        conn.execute(
            """INSERT INTO students (uid, name, major, year, role, status)
               VALUES (?, ?, ?, ?, ?, 'active')""",
            (str(uid), name, major, year, role)
        )
        student_id = conn.execute("SELECT id FROM students WHERE uid=?", (str(uid),)).fetchone()["id"]
        for zone in (zones or ["main_entrance"]):
            conn.execute(
                "INSERT OR IGNORE INTO access_zones (student_id, zone_id) VALUES (?, ?)",
                (student_id, zone)
            )
        logger.info("Student added: uid=%s name=%s", uid, name)
        return student_id


def update_student(uid, **fields):
    """Update student fields by UID. Returns True if found."""
    allowed = {"name", "major", "year", "role", "status", "phone", "access_expires"}
    updates = {k: v for k, v in fields.items() if k in allowed}
    if not updates:
        return False

    updates["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    set_clause = ", ".join(f"{k}=?" for k in updates)
    values = list(updates.values()) + [str(uid)]

    with get_db() as conn:
        cursor = conn.execute(f"UPDATE students SET {set_clause} WHERE uid=?", values)
        return cursor.rowcount > 0


def revoke_student(uid: str, reason: str = "Card lost or stolen"):
    """Revoke a student's card immediately."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with get_db() as conn:
        cursor = conn.execute(
            """UPDATE students SET status='revoked', revoked_at=?, revoked_reason=?, updated_at=?
               WHERE uid=? AND status='active'""",
            (now, reason, now, str(uid))
        )
        if cursor.rowcount > 0:
            logger.warning("Card REVOKED: uid=%s reason=%s", uid, reason)
            return True
        return False


def reactivate_student(uid: str):
    """Reactivate a previously revoked student."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with get_db() as conn:
        cursor = conn.execute(
            """UPDATE students SET status='active', revoked_at=NULL, revoked_reason=NULL, updated_at=?
               WHERE uid=?""",
            (now, str(uid))
        )
        if cursor.rowcount > 0:
            logger.info("Card REACTIVATED: uid=%s", uid)
            return True
        return False


def delete_student(uid: str):
    """Permanently delete a student (GDPR right to erasure)."""
    with get_db() as conn:
        cursor = conn.execute("DELETE FROM students WHERE uid=?", (str(uid),))
        if cursor.rowcount > 0:
            logger.warning("Student DELETED (GDPR): uid=%s", uid)
            return True
        return False


# ─────────────────────────────────────────────
#  Access Schedule Checking
# ─────────────────────────────────────────────
def check_access_schedule(role: str) -> dict:
    """
    Check if the current time falls within the allowed schedule for this role.
    Returns {"allowed": bool, "reason": str, "schedule": {...}}
    """
    now = datetime.now()
    weekday = now.weekday()       # 0=Mon .. 6=Sun
    current_time = now.strftime("%H:%M")

    with get_db() as conn:
        row = conn.execute(
            "SELECT * FROM access_schedules WHERE role=?", (role,)
        ).fetchone()

    if not row:
        # No schedule defined → allow by default
        return {"allowed": True, "reason": "No schedule restrictions", "schedule": None}

    schedule = dict(row)
    allowed_days = [int(d) for d in schedule["allowed_days"].split(",")]

    if weekday not in allowed_days:
        return {
            "allowed": False,
            "reason": f"Access not allowed today ({_day_name(weekday)})",
            "schedule": schedule,
        }

    if not (schedule["start_time"] <= current_time <= schedule["end_time"]):
        return {
            "allowed": False,
            "reason": f"Outside allowed hours ({schedule['start_time']}–{schedule['end_time']})",
            "schedule": schedule,
        }

    return {"allowed": True, "reason": "Within schedule", "schedule": schedule}


def _day_name(weekday: int) -> str:
    return ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"][weekday]


# ─────────────────────────────────────────────
#  Zone access check
# ─────────────────────────────────────────────
def check_zone_access(uid: str, zone_id: str = "main_entrance") -> bool:
    """Check if a student has access to the given zone."""
    with get_db() as conn:
        row = conn.execute("""
            SELECT az.allowed FROM access_zones az
            JOIN students s ON s.id = az.student_id
            WHERE s.uid=? AND az.zone_id=? AND az.allowed=1
        """, (str(uid), zone_id)).fetchone()
        return row is not None


# ─────────────────────────────────────────────
#  Access Logging (append-only audit trail)
# ─────────────────────────────────────────────
def log_access(uid, name=None, status="granted", zone_id="main_entrance",
               door_id="door_1", detection=None, snapshot=None, terminal_ip=None):
    """Log an access event to the database."""
    with get_db() as conn:
        conn.execute(
            """INSERT INTO access_log (uid, name, zone_id, door_id, status,
               detection, snapshot, terminal_ip)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (str(uid), name, zone_id, door_id, status, detection, snapshot, terminal_ip)
        )


def get_access_logs(limit=50):
    """Return the most recent access logs."""
    with get_db() as conn:
        rows = conn.execute(
            "SELECT * FROM access_log ORDER BY timestamp DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]


def get_student_access_history(uid: str, limit=20):
    """Return access history for a specific student."""
    with get_db() as conn:
        rows = conn.execute(
            "SELECT * FROM access_log WHERE uid=? ORDER BY timestamp DESC LIMIT ?",
            (str(uid), limit)
        ).fetchall()
        return [dict(r) for r in rows]


# ─────────────────────────────────────────────
#  Brute-force protection
# ─────────────────────────────────────────────
BRUTE_FORCE_THRESHOLD = 5     # max failed attempts
BRUTE_FORCE_WINDOW    = 60    # seconds

def record_failed_attempt(terminal_ip: str, uid: str):
    """Record a failed scan attempt for brute-force tracking."""
    with get_db() as conn:
        conn.execute(
            "INSERT INTO brute_force_log (terminal_ip, uid_tried) VALUES (?, ?)",
            (terminal_ip, str(uid))
        )


def is_brute_force(terminal_ip: str) -> bool:
    """Check if a terminal has exceeded the failed attempt threshold."""
    with get_db() as conn:
        cutoff = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        # SQLite datetime subtraction
        row = conn.execute("""
            SELECT COUNT(*) as cnt FROM brute_force_log
            WHERE terminal_ip=?
            AND timestamp >= datetime('now', 'localtime', ?)
        """, (terminal_ip, f"-{BRUTE_FORCE_WINDOW} seconds")).fetchone()
        return row["cnt"] >= BRUTE_FORCE_THRESHOLD


# ─────────────────────────────────────────────
#  Admin authentication
# ─────────────────────────────────────────────
def verify_admin(username: str, password: str):
    """Verify admin credentials. Returns admin dict or None."""
    pw_hash = hashlib.sha256(password.encode()).hexdigest()
    with get_db() as conn:
        row = conn.execute(
            "SELECT * FROM admins WHERE username=? AND password_hash=? AND active=1",
            (username, pw_hash)
        ).fetchone()
        return dict(row) if row else None


# ─────────────────────────────────────────────
#  Statistics (for dashboard)
# ─────────────────────────────────────────────
def get_stats():
    """Return system statistics for the dashboard."""
    with get_db() as conn:
        total_students = conn.execute("SELECT COUNT(*) FROM students WHERE status='active'").fetchone()[0]
        total_logs     = conn.execute("SELECT COUNT(*) FROM access_log").fetchone()[0]
        today          = datetime.now().strftime("%Y-%m-%d")
        today_granted  = conn.execute(
            "SELECT COUNT(*) FROM access_log WHERE status='granted' AND timestamp LIKE ?",
            (f"{today}%",)
        ).fetchone()[0]
        today_denied   = conn.execute(
            "SELECT COUNT(*) FROM access_log WHERE status='denied' AND timestamp LIKE ?",
            (f"{today}%",)
        ).fetchone()[0]
        revoked = conn.execute("SELECT COUNT(*) FROM students WHERE status='revoked'").fetchone()[0]

        return {
            "total_students":  total_students,
            "total_logs":      total_logs,
            "today_granted":   today_granted,
            "today_denied":    today_denied,
            "revoked_cards":   revoked,
            "generated_at":    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
