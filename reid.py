"""
============================================================
  FSSM v3.0 — Re-Identification by Appearance (ReID)
  ────────────────────────────────────────────────────
  Uses TorchReID (OSNet) to extract 512-dim appearance
  vectors from person crops and match against a reference
  database built from assets/.

  Fallback: disabled gracefully if torchreid unavailable.
============================================================
"""

import os
import logging
import numpy as np

logger = logging.getLogger("unisec.reid")

# ── Optional imports ──────────────────────────────────────
try:
    import torch
    import torchvision.transforms as T
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    logger.warning("PyTorch not found — ReID module disabled.")

try:
    import torchreid
    TORCHREID_AVAILABLE = True
except ImportError:
    TORCHREID_AVAILABLE = False
    if TORCH_AVAILABLE:
        logger.warning("torchreid not installed — ReID module disabled.")

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

# ReID standard input size
REID_W, REID_H = 128, 256

# ── Module state ──────────────────────────────────────────
_model        = None
_transform    = None
_embeddings:  list = []    # reference vectors
_uids:        list = []
_names:       list = []
_loaded:      bool = False
_device       = "cpu"


# ─────────────────────────────────────────────
#  Build preprocessing transform
# ─────────────────────────────────────────────
def _build_transform():
    if not TORCH_AVAILABLE:
        return None
    return T.Compose([
        T.ToPILImage(),
        T.Resize((REID_H, REID_W)),
        T.ToTensor(),
        T.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


# ─────────────────────────────────────────────
#  Load TorchReID model
# ─────────────────────────────────────────────
def load_model(backbone: str = "osnet_x1_0") -> bool:
    """
    Initialize TorchReID backbone.
    backbone options: osnet_x0_25, osnet_x1_0, resnet50_mid
    """
    global _model, _transform, _device, _loaded

    if not TORCH_AVAILABLE or not TORCHREID_AVAILABLE or not CV2_AVAILABLE:
        _loaded = False
        return False

    try:
        _device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info("ReID loading %s on %s ...", backbone, _device)

        _model = torchreid.models.build_model(
            name=backbone,
            num_classes=1000,
            pretrained=True,
        )
        _model = _model.to(_device)
        _model.eval()

        _transform = _build_transform()

        logger.info("ReID model ready: %s / %s", backbone, _device)
        return True

    except Exception as e:
        logger.error("ReID model load failed: %s", e)
        _model  = None
        _loaded = False
        return False


# ─────────────────────────────────────────────
#  Extract embedding from an image crop
# ─────────────────────────────────────────────
def _extract_embedding(bgr_crop: np.ndarray) -> "np.ndarray | None":
    """Extract 512-dim L2-normalized embedding from a BGR crop."""
    if _model is None or _transform is None:
        return None
    try:
        rgb = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB)
        tensor = _transform(rgb).unsqueeze(0).to(_device)
        with torch.no_grad():
            feat = _model(tensor)
        feat = feat.cpu().numpy().flatten()
        norm = np.linalg.norm(feat)
        return feat / norm if norm > 0 else feat
    except Exception as e:
        logger.debug("Embedding extraction error: %s", e)
        return None


# ─────────────────────────────────────────────
#  Build reference database from assets/
# ─────────────────────────────────────────────
def build_reference_db() -> int:
    """
    Compute embeddings for all images in assets/.
    Multiple images per UID are averaged into one representative vector.
    Returns number of UIDs indexed.
    """
    global _embeddings, _uids, _names, _loaded

    if not TORCH_AVAILABLE or not TORCHREID_AVAILABLE or _model is None:
        _loaded = True
        return 0

    try:
        import database as db_module
        db_available = True
    except ImportError:
        db_available = False

    _embeddings, _uids, _names = [], [], []
    uid_vecs: dict[str, list] = {}

    if not os.path.isdir(ASSETS_DIR):
        logger.warning("assets/ folder not found for ReID.")
        _loaded = True
        return 0

    for uid_folder in sorted(os.listdir(ASSETS_DIR)):
        folder_path = os.path.join(ASSETS_DIR, uid_folder)
        if not os.path.isdir(folder_path):
            continue
        uid  = uid_folder
        name = uid
        if db_available:
            student = db_module.find_student_by_uid(uid)
            if student:
                name = student["name"]

        vecs = []
        for fname in sorted(os.listdir(folder_path)):
            if os.path.splitext(fname)[1].lower() not in IMAGE_EXTENSIONS:
                continue
            img_path = os.path.join(folder_path, fname)
            img = cv2.imread(img_path)
            if img is None:
                continue
            vec = _extract_embedding(img)
            if vec is not None:
                vecs.append(vec)

        if vecs:
            uid_vecs[uid] = (name, np.mean(vecs, axis=0))

    for uid, (name, vec) in uid_vecs.items():
        norm = np.linalg.norm(vec)
        _embeddings.append(vec / norm if norm > 0 else vec)
        _uids.append(uid)
        _names.append(name)

    _loaded = True
    logger.info("ReID reference DB: %d UIDs indexed.", len(_embeddings))
    return len(_embeddings)


# ─────────────────────────────────────────────
#  Runtime identification
# ─────────────────────────────────────────────
def identify_person(bgr_crop: np.ndarray, threshold: float = 0.70) -> dict:
    """
    Identify a person from a full-body BGR crop.

    Returns:
      { uid, name, confidence, method: "reid" }
      uid=None if no match above threshold.
    """
    if not _loaded or not _embeddings or _model is None:
        return {"uid": None, "name": "Unknown", "confidence": 0.0, "method": "reid"}

    vec = _extract_embedding(bgr_crop)
    if vec is None:
        return {"uid": None, "name": "Unknown", "confidence": 0.0, "method": "reid"}

    # Cosine similarity (vectors are L2-normalized, so dot product = cosine sim)
    sims = np.array([float(np.dot(vec, ref)) for ref in _embeddings])
    best_idx  = int(np.argmax(sims))
    best_sim  = float(sims[best_idx])

    if best_sim < threshold:
        return {"uid": None, "name": "Unknown", "confidence": best_sim, "method": "reid"}

    return {
        "uid":        _uids[best_idx],
        "name":       _names[best_idx],
        "confidence": round(best_sim, 3),
        "method":     "reid",
    }


def add_reference(uid: str, name: str, bgr_image: np.ndarray) -> bool:
    """Add a single new reference embedding (no full rebuild needed)."""
    if _model is None:
        return False
    vec = _extract_embedding(bgr_image)
    if vec is None:
        return False
    _embeddings.append(vec)
    _uids.append(uid)
    _names.append(name)
    logger.info("ReID: added reference for uid=%s", uid)
    return True


def is_available() -> bool:
    return _loaded and _model is not None
