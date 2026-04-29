"""Train face embeddings from assets/ using DeepFace and export encodings.pkl."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any

import numpy as np

from cache_utils import save_pickle
from database import get_name_from_uid

logger = logging.getLogger("unisec.train_face")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

# ── DeepFace settings (match face_module.py) ──────────────
DEEPFACE_MODEL    = "Facenet512"
DEEPFACE_DETECTOR = "opencv"

try:
    from deepface import DeepFace
    DEEPFACE_AVAILABLE = True
    logger.info("DeepFace available — model: %s, detector: %s", DEEPFACE_MODEL, DEEPFACE_DETECTOR)
except ImportError:
    DEEPFACE_AVAILABLE = False
    logger.warning("deepface not installed. Run: pip install deepface tf-keras")

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable


def _compute_assets_hash(assets_dir: str | Path) -> str:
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
                h.update(str(img_path.stat().st_mtime).encode())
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


def _get_embedding(img_path: Path) -> np.ndarray | None:
    """Extract embedding via DeepFace. Returns None if no face found."""
    try:
        result = DeepFace.represent(
            img_path=str(img_path),
            model_name=DEEPFACE_MODEL,
            detector_backend=DEEPFACE_DETECTOR,
            enforce_detection=True,
            align=True,
        )
        if result:
            return np.array(result[0]["embedding"], dtype=np.float32)
    except Exception as exc:
        logger.debug("DeepFace.represent failed for %s: %s", img_path.name, exc)
    return None


def train_face(
    assets_dir: str | Path = "assets",
    output_file: str | Path = "encodings.pkl",
) -> dict[str, Any]:
    """
    Build face embeddings from all asset images using DeepFace.

    Saved format (compatible with face_module.py cache):
    {
      "hash":       str,
      "embeddings": list[np.ndarray],
      "uids":       list[str],
      "names":      list[str],
    }
    """
    if not DEEPFACE_AVAILABLE:
        logger.warning("DeepFace unavailable — writing empty cache.")
        save_pickle(output_file, {"hash": "", "embeddings": [], "uids": [], "names": []})
        return {"images_processed": 0, "encodings_saved": 0,
                "skipped_no_face": 0, "skipped_error": 0, "output_file": str(output_file)}

    images = _list_asset_images(assets_dir)
    embeddings: list[np.ndarray] = []
    uids:  list[str] = []
    names: list[str] = []
    processed        = 0
    skipped_no_face  = 0
    skipped_error    = 0

    logger.info("Processing %d images with DeepFace (%s)…", len(images), DEEPFACE_MODEL)

    for uid, img_path in tqdm(images, desc="Face training", unit="img"):
        processed += 1
        try:
            emb = _get_embedding(img_path)
        except Exception as exc:
            skipped_error += 1
            logger.warning("Error processing %s: %s", img_path.name, exc)
            continue

        if emb is None:
            skipped_no_face += 1
            logger.debug("No face detected, skipped: %s", img_path.name)
            continue

        embeddings.append(emb)
        uids.append(uid)
        names.append(get_name_from_uid(uid, default=uid))

    payload = {
        "hash":       _compute_assets_hash(assets_dir),
        "embeddings": embeddings,
        "uids":       uids,
        "names":      names,
    }
    save_pickle(output_file, payload)

    summary = {
        "images_processed": processed,
        "encodings_saved":  len(embeddings),
        "skipped_no_face":  skipped_no_face,
        "skipped_error":    skipped_error,
        "output_file":      str(output_file),
    }
    logger.info("Face training summary: %s", summary)
    return summary


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    train_face()
