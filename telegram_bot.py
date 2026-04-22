"""
============================================================
  FSSM v4.0 — Telegram Alert Module
  ────────────────────────────────────
  Sends text + image alerts to a Telegram chat when an
  unknown person is detected for too many consecutive frames.

  Configure via environment variables:
    TELEGRAM_BOT_TOKEN  — your bot token from @BotFather
    TELEGRAM_CHAT_ID    — target chat / group ID
============================================================
"""

import os
import io
import time
import logging
import threading
from typing import Optional

import requests
import cv2
import numpy as np

logger = logging.getLogger("unisec.telegram")

BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
CHAT_ID   = os.getenv("TELEGRAM_CHAT_ID",   "")

_last_alert_time: float = 0.0
_alert_cooldown: float  = 30.0   # seconds between alerts
_lock = threading.Lock()
_enabled = False


def configure(token: str, chat_id: str, cooldown: float = 30.0) -> bool:
    """Configure at runtime (also reads from env on import)."""
    global BOT_TOKEN, CHAT_ID, _alert_cooldown, _enabled
    BOT_TOKEN       = token or BOT_TOKEN
    CHAT_ID         = chat_id or CHAT_ID
    _alert_cooldown = cooldown
    _enabled        = bool(BOT_TOKEN and CHAT_ID)
    if _enabled:
        logger.info("Telegram alerts enabled (chat_id=%s).", CHAT_ID)
    else:
        logger.warning("Telegram not configured — set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID.")
    return _enabled


# Auto-configure from env on import
configure(BOT_TOKEN, CHAT_ID)


def is_configured() -> bool:
    return bool(BOT_TOKEN and CHAT_ID)


def _send_message(text: str) -> bool:
    try:
        url  = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
        resp = requests.post(url, json={"chat_id": CHAT_ID, "text": text,
                                        "parse_mode": "HTML"}, timeout=8)
        return resp.status_code == 200
    except Exception as e:
        logger.warning("Telegram sendMessage failed: %s", e)
        return False


def _send_photo(image_bytes: bytes, caption: str = "") -> bool:
    try:
        url  = f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto"
        resp = requests.post(url, data={"chat_id": CHAT_ID, "caption": caption},
                             files={"photo": ("alert.jpg", image_bytes, "image/jpeg")},
                             timeout=12)
        return resp.status_code == 200
    except Exception as e:
        logger.warning("Telegram sendPhoto failed: %s", e)
        return False


def send_intruder_alert(frame: Optional[np.ndarray] = None,
                        location: str = "main entrance") -> bool:
    """
    Send an intruder alert with an optional frame snapshot.
    Respects cooldown to avoid spam.
    """
    global _last_alert_time

    if not is_configured():
        return False

    with _lock:
        now = time.monotonic()
        if (now - _last_alert_time) < _alert_cooldown:
            return False
        _last_alert_time = now

    from datetime import datetime
    ts_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    text = (
        f"🚨 <b>INTRUDER ALERT</b>\n\n"
        f"📍 Location: {location}\n"
        f"🕐 Time: {ts_str}\n"
        f"⚠️ Unauthorized person detected!"
    )

    def _send():
        if frame is not None:
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ok:
                _send_photo(buf.tobytes(), caption=f"🚨 Intruder detected at {location} — {ts_str}")
                return
        _send_message(text)

    threading.Thread(target=_send, daemon=True).start()
    logger.info("Telegram intruder alert dispatched.")
    return True


def send_text(message: str) -> bool:
    """Send a plain text notification (fire-and-forget)."""
    if not is_configured():
        return False
    threading.Thread(target=_send_message, args=(message,), daemon=True).start()
    return True


def test_connection() -> dict:
    """Test the bot token and chat ID. Returns {ok, message}."""
    if not is_configured():
        return {"ok": False, "message": "Bot token or chat ID not configured."}
    try:
        url  = f"https://api.telegram.org/bot{BOT_TOKEN}/getMe"
        resp = requests.get(url, timeout=8)
        if resp.status_code == 200:
            bot_name = resp.json().get("result", {}).get("username", "?")
            ok = send_text(f"✅ UniSec v4 connected. Bot: @{bot_name}")
            return {"ok": True, "message": f"Connected as @{bot_name}"}
        return {"ok": False, "message": f"HTTP {resp.status_code}"}
    except Exception as e:
        return {"ok": False, "message": str(e)}
