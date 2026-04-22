"""SQLite data layer for UniSec/FSSM app (v2-compatible + v3-ready)."""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timedelta
from typing import Any

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "unisec.db")
STUDENTS_JSON_PATH = os.path.join(BASE_DIR, "students.json")

_students_cache: dict[str, dict[str, Any]] = {}


def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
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


def init_db() -> None:
    with _conn() as conn:
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS students (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                uid TEXT NOT NULL UNIQUE,
                name TEXT NOT NULL,
                major TEXT DEFAULT 'N/A',
                year TEXT DEFAULT 'N/A',
                role TEXT DEFAULT 'student',
                zones TEXT DEFAULT '[]',
                status TEXT DEFAULT 'active',
                revoked_reason TEXT,
                access_expires TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS access_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                uid TEXT NOT NULL,
                name TEXT,
                status TEXT NOT NULL,
                terminal_ip TEXT,
                zone_id TEXT,
                detection TEXT,
                snapshot TEXT,
                timestamp TEXT DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS failed_attempts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ip TEXT NOT NULL,
                uid TEXT,
                timestamp TEXT DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.commit()


def find_student_by_uid(uid: str) -> dict[str, Any] | None:
    with _conn() as conn:
        row = conn.execute(
            "SELECT * FROM students WHERE uid = ? LIMIT 1", (uid,)
        ).fetchone()
    return _row_to_student(row)


def get_all_students() -> list[dict[str, Any]]:
    with _conn() as conn:
        rows = conn.execute(
            "SELECT * FROM students ORDER BY name COLLATE NOCASE ASC"
        ).fetchall()
    return [_row_to_student(r) for r in rows if r is not None]


def add_student(
    uid: str,
    name: str,
    major: str = "N/A",
    year: str = "N/A",
    role: str = "student",
    zones: list[str] | None = None,
) -> int:
    zones = zones or ["main_entrance"]
    with _conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO students (uid, name, major, year, role, zones, status)
            VALUES (?, ?, ?, ?, ?, ?, 'active')
            """,
            (uid, name, major, year, role, json.dumps(zones)),
        )
        conn.commit()
        return int(cur.lastrowid)


def update_student(uid: str, **fields: Any) -> bool:
    allowed = {
        "name",
        "major",
        "year",
        "role",
        "zones",
        "status",
        "access_expires",
        "revoked_reason",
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
    values = list(updates.values()) + [uid]
    with _conn() as conn:
        cur = conn.execute(
            f"UPDATE students SET {assignments} WHERE uid = ?",
            values,
        )
        conn.commit()
        return cur.rowcount > 0


def delete_student(uid: str) -> bool:
    with _conn() as conn:
        cur = conn.execute("DELETE FROM students WHERE uid = ?", (uid,))
        conn.commit()
        return cur.rowcount > 0


def revoke_student(uid: str, reason: str) -> bool:
    with _conn() as conn:
        cur = conn.execute(
            """
            UPDATE students
               SET status = 'revoked',
                   revoked_reason = ?
             WHERE uid = ? AND status != 'revoked'
            """,
            (reason, uid),
        )
        conn.commit()
        return cur.rowcount > 0


def reactivate_student(uid: str) -> bool:
    with _conn() as conn:
        cur = conn.execute(
            """
            UPDATE students
               SET status = 'active',
                   revoked_reason = NULL
             WHERE uid = ?
            """,
            (uid,),
        )
        conn.commit()
        return cur.rowcount > 0


def log_access(
    uid: str,
    name: str | None = None,
    status: str = "unknown",
    terminal_ip: str | None = None,
    zone_id: str | None = None,
    detection: str | None = None,
    snapshot: str | None = None,
) -> None:
    with _conn() as conn:
        conn.execute(
            """
            INSERT INTO access_logs (uid, name, status, terminal_ip, zone_id, detection, snapshot)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (uid, name, status, terminal_ip, zone_id, detection, snapshot),
        )
        conn.commit()


def get_access_logs(limit: int = 50) -> list[dict[str, Any]]:
    limit = max(1, min(int(limit), 10_000))
    with _conn() as conn:
        rows = conn.execute(
            "SELECT * FROM access_logs ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def get_student_access_history(uid: str, limit: int = 10) -> list[dict[str, Any]]:
    limit = max(1, min(int(limit), 200))
    with _conn() as conn:
        rows = conn.execute(
            """
            SELECT * FROM access_logs
             WHERE uid = ?
             ORDER BY id DESC
             LIMIT ?
            """,
            (uid, limit),
        ).fetchall()
    return [dict(r) for r in rows]


def record_failed_attempt(ip: str, uid: str | None = None) -> None:
    with _conn() as conn:
        conn.execute(
            "INSERT INTO failed_attempts (ip, uid) VALUES (?, ?)",
            (ip, uid),
        )
        conn.commit()


def is_brute_force(ip: str, max_attempts: int = 5, window_minutes: int = 5) -> bool:
    cutoff = (datetime.now() - timedelta(minutes=window_minutes)).strftime(
        "%Y-%m-%d %H:%M:%S"
    )
    with _conn() as conn:
        row = conn.execute(
            """
            SELECT COUNT(*) AS c
              FROM failed_attempts
             WHERE ip = ? AND timestamp >= ?
            """,
            (ip, cutoff),
        ).fetchone()
    count = int(row["c"] if row else 0)
    return count >= max_attempts


def check_access_schedule(role: str) -> dict[str, Any]:
    """Simple policy-based access windows by role."""
    hour = datetime.now().hour
    policy = {
        "student": (7, 22),
        "teacher": (6, 23),
        "staff": (0, 24),
        "admin": (0, 24),
    }
    start, end = policy.get((role or "student").lower(), policy["student"])
    allowed = start <= hour < end
    if allowed:
        return {"allowed": True, "reason": "Within allowed schedule"}
    return {
        "allowed": False,
        "reason": f"Access allowed from {start:02d}:00 to {end:02d}:00",
    }


def get_stats() -> dict[str, Any]:
    today = datetime.now().strftime("%Y-%m-%d")
    with _conn() as conn:
        total_students = conn.execute(
            "SELECT COUNT(*) AS c FROM students"
        ).fetchone()["c"]
        active_students = conn.execute(
            "SELECT COUNT(*) AS c FROM students WHERE status = 'active'"
        ).fetchone()["c"]
        suspended_students = conn.execute(
            "SELECT COUNT(*) AS c FROM students WHERE status = 'suspended'"
        ).fetchone()["c"]
        revoked_students = conn.execute(
            "SELECT COUNT(*) AS c FROM students WHERE status = 'revoked'"
        ).fetchone()["c"]
        total_logs = conn.execute(
            "SELECT COUNT(*) AS c FROM access_logs"
        ).fetchone()["c"]
        granted_today = conn.execute(
            """
            SELECT COUNT(*) AS c
              FROM access_logs
             WHERE status = 'granted' AND date(timestamp) = ?
            """,
            (today,),
        ).fetchone()["c"]
        denied_today = conn.execute(
            """
            SELECT COUNT(*) AS c
              FROM access_logs
             WHERE status IN ('denied', 'blocked', 'outside_hours')
               AND date(timestamp) = ?
            """,
            (today,),
        ).fetchone()["c"]

    return {
        "students_total": int(total_students),
        "students_active": int(active_students),
        "students_suspended": int(suspended_students),
        "students_revoked": int(revoked_students),
        "logs_total": int(total_logs),
        "granted_today": int(granted_today),
        "denied_today": int(denied_today),
    }


def load_students(file_path: str = STUDENTS_JSON_PATH, force_reload: bool = False) -> dict[str, dict[str, Any]]:
    """
    Load students metadata from students.json.

    Supported formats:
      {"students": [{...}, ...]}
      [{...}, ...]
    """
    global _students_cache
    if _students_cache and not force_reload:
        return _students_cache

    students_map: dict[str, dict[str, Any]] = {}
    if os.path.exists(file_path):
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            records = data.get("students", []) if isinstance(data, dict) else data
            if isinstance(records, list):
                for row in records:
                    if not isinstance(row, dict):
                        continue
                    uid = str(row.get("uid", "")).strip()
                    if uid:
                        students_map[uid] = row
        except (OSError, json.JSONDecodeError):
            students_map = {}

    # Fallback to SQLite table if JSON is missing/empty.
    if not students_map:
        for student in get_all_students():
            uid = str(student.get("uid", "")).strip()
            if uid:
                students_map[uid] = student

    _students_cache = students_map
    return _students_cache


def get_name_from_uid(uid: str, default: str | None = None) -> str:
    """Resolve student's display name from UID using loaded metadata."""
    student = load_students().get(str(uid))
    if student:
        name = str(student.get("name", "")).strip()
        if name:
            return name
    if default is not None:
        return default
    return str(uid)
