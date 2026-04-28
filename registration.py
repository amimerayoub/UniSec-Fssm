"""
============================================================
  UniSec FSSM v5.0 — User Registration Module
  ─────────────────────────────────────────────
  Handles student registration with:
   • Full validation (CNE, Student ID uniqueness)
   • SQLite storage with extended schema
   • Auto-folder creation in assets/
   • QR code generation per student (optional)
   • Registration audit log
============================================================
"""

import os
import re
import json
import logging
import hashlib
from datetime import datetime
from typing import Optional

logger = logging.getLogger("unisec.registration")

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.join(BASE_DIR, "assets")


# ─────────────────────────────────────────────
#  Validation helpers
# ─────────────────────────────────────────────
def validate_student_id(sid: str) -> tuple[bool, str]:
    """Student ID: 6–12 alphanumeric characters."""
    sid = sid.strip()
    if not sid:
        return False, "Student ID is required."
    if not re.match(r'^[A-Za-z0-9]{4,15}$', sid):
        return False, "Student ID must be 4–15 alphanumeric characters."
    return True, "OK"


def validate_cne(cne: str) -> tuple[bool, str]:
    """CNE: Moroccan student national code — letters + digits, 8–12 chars."""
    cne = cne.strip().upper()
    if not cne:
        return False, "CNE is required."
    if not re.match(r'^[A-Z]{1,3}[0-9]{6,10}$', cne):
        return False, "CNE format: 1–3 letters followed by 6–10 digits (e.g. G123456789)."
    return True, "OK"


def validate_email(email: str) -> tuple[bool, str]:
    """Basic email validation (optional field)."""
    if not email or not email.strip():
        return True, "OK"   # optional
    if not re.match(r'^[^@\s]+@[^@\s]+\.[^@\s]+$', email.strip()):
        return False, "Invalid email format."
    return True, "OK"


def validate_full_name(name: str) -> tuple[bool, str]:
    if not name or len(name.strip()) < 3:
        return False, "Full name must be at least 3 characters."
    if len(name.strip()) > 100:
        return False, "Full name too long (max 100 characters)."
    return True, "OK"


def validate_specialty(specialty: str) -> tuple[bool, str]:
    if not specialty or len(specialty.strip()) < 2:
        return False, "Specialty / department is required."
    return True, "OK"


def validate_registration_form(data: dict) -> dict:
    """
    Validate all registration fields.

    Args:
        data: dict with keys: full_name, student_id, cne, specialty, email (optional)

    Returns:
        { "valid": bool, "errors": {field: message}, "cleaned": {field: value} }
    """
    errors = {}
    cleaned = {}

    # Full name
    ok, msg = validate_full_name(data.get("full_name", ""))
    if ok:
        cleaned["full_name"] = data["full_name"].strip().title()
    else:
        errors["full_name"] = msg

    # Student ID
    sid = data.get("student_id", "").strip()
    ok, msg = validate_student_id(sid)
    if ok:
        cleaned["student_id"] = sid.upper()
    else:
        errors["student_id"] = msg

    # CNE
    cne = data.get("cne", "").strip()
    ok, msg = validate_cne(cne)
    if ok:
        cleaned["cne"] = cne.upper()
    else:
        errors["cne"] = msg

    # Specialty
    ok, msg = validate_specialty(data.get("specialty", ""))
    if ok:
        cleaned["specialty"] = data["specialty"].strip()
    else:
        errors["specialty"] = msg

    # Email (optional)
    email = data.get("email", "").strip()
    ok, msg = validate_email(email)
    if ok:
        cleaned["email"] = email.lower() if email else ""
    else:
        errors["email"] = msg

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "cleaned": cleaned,
    }


# ─────────────────────────────────────────────
#  Registration service
# ─────────────────────────────────────────────
def register_student(
    full_name: str,
    student_id: str,
    cne: str,
    specialty: str,
    email: str = "",
    role: str = "student",
    year: str = "N/A",
) -> dict:
    """
    Full registration flow:
    1. Validate inputs
    2. Check uniqueness (student_id, cne)
    3. Insert into database
    4. Create assets/<student_id>/ folder
    5. Log the registration event

    Returns:
        { "success": bool, "message": str, "errors": dict, "uid": str | None }
    """
    import database as db

    # ── Validate ──────────────────────────────────────────
    validation = validate_registration_form({
        "full_name":  full_name,
        "student_id": student_id,
        "cne":        cne,
        "specialty":  specialty,
        "email":      email,
    })

    if not validation["valid"]:
        return {
            "success": False,
            "message": "Validation failed.",
            "errors":  validation["errors"],
            "uid":     None,
        }

    cleaned = validation["cleaned"]
    uid     = cleaned["student_id"]

    # ── Uniqueness checks ─────────────────────────────────
    if db.find_student_by_uid(uid):
        return {
            "success": False,
            "message": f"Student ID '{uid}' is already registered.",
            "errors":  {"student_id": "This student ID already exists."},
            "uid":     None,
        }

    existing_cne = db.find_student_by_cne(cleaned["cne"])
    if existing_cne:
        return {
            "success": False,
            "message": f"CNE '{cleaned['cne']}' is already registered.",
            "errors":  {"cne": "This CNE already exists."},
            "uid":     None,
        }

    # ── Insert to DB ──────────────────────────────────────
    try:
        db.add_student(
            uid=uid,
            name=cleaned["full_name"],
            major=cleaned["specialty"],
            year=year,
            role=role,
            cne=cleaned["cne"],
            email=cleaned["email"],
            zones=["main_entrance"],
        )
    except Exception as e:
        logger.error("DB insert failed for uid=%s: %s", uid, e)
        return {
            "success": False,
            "message": "Database error during registration. Please try again.",
            "errors":  {},
            "uid":     None,
        }

    # ── Create assets folder ──────────────────────────────
    uid_dir = os.path.join(ASSETS_DIR, uid)
    os.makedirs(uid_dir, exist_ok=True)

    # ── Audit log ─────────────────────────────────────────
    logger.info(
        "REGISTERED: uid=%s name='%s' cne=%s specialty='%s' email='%s'",
        uid, cleaned["full_name"], cleaned["cne"],
        cleaned["specialty"], cleaned["email"],
    )

    return {
        "success": True,
        "message": f"Student '{cleaned['full_name']}' registered successfully.",
        "errors":  {},
        "uid":     uid,
        "data":    cleaned,
    }


def get_registration_stats() -> dict:
    """Return registration statistics for the admin dashboard."""
    import database as db
    students = db.get_all_students()
    total    = len(students)
    by_specialty = {}
    for s in students:
        sp = s.get("major", "Unknown")
        by_specialty[sp] = by_specialty.get(sp, 0) + 1

    return {
        "total":        total,
        "by_specialty": by_specialty,
        "active":       sum(1 for s in students if s.get("status") == "active"),
        "revoked":      sum(1 for s in students if s.get("status") == "revoked"),
    }
