"""Helpers to persist/load cached training artifacts with pickle."""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Any

logger = logging.getLogger("unisec.cache")


def save_pickle(file: str | Path, data: Any) -> None:
    """Save Python object to a pickle file, creating parent dirs if needed."""
    path = Path(file)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
    logger.info("Cache saved: %s", path)


def load_pickle(file: str | Path) -> Any:
    """Load Python object from a pickle file."""
    path = Path(file)
    with path.open("rb") as f:
        data = pickle.load(f)
    logger.info("Cache loaded: %s", path)
    return data
