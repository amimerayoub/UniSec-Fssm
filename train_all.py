"""Run full training pipeline: Face + ReID from assets/."""

from __future__ import annotations

import logging
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def _count_asset_images(assets_dir: str | Path) -> int:
    assets_path = Path(assets_dir)
    if not assets_path.exists():
        return 0
    return sum(
        1
        for p in assets_path.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    logger = logging.getLogger("unisec.train_all")

    try:
        from database import load_students
        students = load_students()
        logger.info("Loaded %d students from DB", len(students))
    except Exception as e:
        logger.warning("Could not load students: %s", e)
        students = {}

    total_images = _count_asset_images("assets")
    logger.info("Found %d images in assets/", total_images)

    # Face training
    face_summary = {"encodings_saved": 0}
    try:
        from train_face import train_face
        face_summary = train_face(assets_dir="assets", output_file="encodings.pkl")
    except Exception as e:
        logger.error("Face training failed: %s", e)

    # ReID training
    reid_summary = {"uids_indexed": 0}
    try:
        from train_reid import train_reid
        reid_summary = train_reid(assets_dir="assets", output_file="reid_embeddings.pkl")
    except Exception as e:
        logger.error("ReID training failed: %s", e)

    print("\n=== TRAINING SUMMARY ===")
    print(f"students: {len(students)}")
    print(f"images_processed: {total_images}")
    print(f"face_encodings: {face_summary['encodings_saved']}")
    print(f"reid_uids: {reid_summary['uids_indexed']}")
    print("files_generated: encodings.pkl, reid_embeddings.pkl")


if __name__ == "__main__":
    main()
