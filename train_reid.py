"""Train TorchReID embeddings from assets/ and export reid_embeddings.pkl."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from cache_utils import save_pickle

logger = logging.getLogger("unisec.train_reid")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
REID_W, REID_H = 128, 256

try:
    import torch
    import torchreid
    import torchvision.transforms as T
    TORCHREID_AVAILABLE = True
except ImportError:
    TORCHREID_AVAILABLE = False
    logger.warning("torchreid/torch not installed — ReID training will be skipped.")

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable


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


def _build_transform() -> T.Compose:
    # Standard ReID preprocessing: resize + ImageNet normalization.
    return T.Compose(
        [
            T.ToPILImage(),
            T.Resize((REID_H, REID_W)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def _l2_normalize(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 0 else vector


def train_reid(
    assets_dir: str | Path = "assets",
    output_file: str | Path = "reid_embeddings.pkl",
    backbone: str = "osnet_x1_0",
) -> dict[str, Any]:
    """
    Train appearance embeddings from assets and average per UID.

    Saved format:
    {
      "uid1": [embedding values...],
      "uid2": [embedding values...]
    }
    """
    if not TORCHREID_AVAILABLE:
        logger.warning("torchreid not available — writing empty ReID cache.")
        save_pickle(output_file, {})
        return {
            "images_processed": 0,
            "uids_indexed": 0,
            "skipped_error": 0,
            "output_file": str(output_file),
        }

    # Keep model cache inside project to avoid permission issues.
    torch_home = Path(".torch_cache").resolve()
    torch_home.mkdir(parents=True, exist_ok=True)
    os.environ["TORCH_HOME"] = str(torch_home)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Loading TorchReID model: %s on %s", backbone, device)
    model = torchreid.models.build_model(name=backbone, num_classes=1000, pretrained=True)
    model = model.to(device)
    model.eval()

    transform = _build_transform()
    images = _list_asset_images(assets_dir)
    uid_vectors: dict[str, list[np.ndarray]] = {}
    processed = 0
    skipped_error = 0

    for uid, img_path in tqdm(images, desc="ReID training", unit="img"):
        processed += 1
        try:
            # ReID uses person crop; here full image is treated as person crop.
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                raise ValueError("cv2.imread returned None")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            tensor = transform(rgb).unsqueeze(0).to(device)
            with torch.no_grad():
                feature = model(tensor).cpu().numpy().reshape(-1).astype(np.float32)
            feature = _l2_normalize(feature)
        except Exception as exc:
            skipped_error += 1
            logger.warning("Corrupted/invalid image skipped: %s (%s)", img_path, exc)
            continue

        uid_vectors.setdefault(uid, []).append(feature)

    reid_db: dict[str, list[float]] = {}
    for uid, vectors in uid_vectors.items():
        mean_vec = np.mean(np.stack(vectors, axis=0), axis=0).astype(np.float32)
        mean_vec = _l2_normalize(mean_vec)
        reid_db[uid] = mean_vec.tolist()

    save_pickle(output_file, reid_db)

    summary = {
        "images_processed": processed,
        "uids_indexed": len(reid_db),
        "skipped_error": skipped_error,
        "output_file": str(output_file),
    }
    logger.info("ReID training summary: %s", summary)
    return summary


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    train_reid()
