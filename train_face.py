"""Train face-recognition encodings from assets/ and export encodings.pkl."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any

from cache_utils import save_pickle
from database import get_name_from_uid

logger = logging.getLogger("unisec.train_face")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

try:
    import face_recognition
    FACE_RECOGNITION_AVAILABLE = True
except Exception:
    FACE_RECOGNITION_AVAILABLE = False

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable


def _compute_assets_hash(assets_dir: str | Path) -> str:
    """MD5 hash of all asset filenames + sizes for cache invalidation."""
    h = hashlib.md5()
    assets_path = Path(assets_dir)
    if not assets_path.exists():
        return h.hexdigest()
    for uid_dir in sorted(assets_path.iterdir()):
        if not uid_dir.is_dir():
            continue
        for img_path in sorted(uid_dir.iterdir()):
            if img_path.suffix.lower() in IMAGE_EXTENSIONS:
                h.update(img_path.name.encode())
                h.update(str(img_path.stat().st_size).encode())
    return h.hexdigest()


def _list_asset_images(assets_dir: str | Path) -> list[tuple[str, Path]]:
    assets_path = Path(assets_dir)
    image_items: list[tuple[str, Path]] = []
    if not assets_path.exists():
        return image_items

    for uid_dir in sorted(assets_path.iterdir()):
        if not uid_dir.is_dir():
            continue
        uid = uid_dir.name
        for img_path in sorted(uid_dir.iterdir()):
            if img_path.suffix.lower() in IMAGE_EXTENSIONS:
                image_items.append((uid, img_path))
    return image_items


def train_face(
    assets_dir: str | Path = "assets",
    output_file: str | Path = "encodings.pkl",
) -> dict[str, Any]:
    """
    Train face encodings from all asset images.

    Saved format:
    {
      "encodings": [...],
      "uids": [...],
      "names": [...]
    }
    """
    images = _list_asset_images(assets_dir)
    encodings = []
    uids: list[str] = []
    names: list[str] = []
    processed = 0
    skipped_no_face = 0
    skipped_error = 0

    if not FACE_RECOGNITION_AVAILABLE:
        logger.warning(
            "face_recognition is not available on this Python runtime; writing empty encodings cache."
        )
        payload = {"hash": "", "encodings": [], "uids": [], "names": []}
        save_pickle(output_file, payload)
        summary = {
            "images_processed": 0,
            "encodings_saved": 0,
            "skipped_no_face": 0,
            "skipped_error": 0,
            "output_file": str(output_file),
        }
        logger.info("Face training summary: %s", summary)
        return summary

    for uid, img_path in tqdm(images, desc="Face training", unit="img"):
        processed += 1
        try:
            image = face_recognition.load_image_file(str(img_path))
            face_vectors = face_recognition.face_encodings(image)
        except Exception as exc:
            skipped_error += 1
            logger.warning("Corrupted/invalid image skipped: %s (%s)", img_path, exc)
            continue

        if not face_vectors:
            skipped_no_face += 1
            logger.warning("No face detected, skipped: %s", img_path)
            continue

        encodings.append(face_vectors[0])
        uids.append(uid)
        names.append(get_name_from_uid(uid, default=uid))

    payload = {
        "hash":      _compute_assets_hash(assets_dir),
        "encodings": encodings,
        "uids":      uids,
        "names":     names,
    }
    save_pickle(output_file, payload)

    summary = {
        "images_processed": processed,
        "encodings_saved": len(encodings),
        "skipped_no_face": skipped_no_face,
        "skipped_error": skipped_error,
        "output_file": str(output_file),
    }
    logger.info("Face training summary: %s", summary)
    return summary


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    train_face()
