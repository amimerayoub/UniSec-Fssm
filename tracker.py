"""
============================================================
  FSSM v3.0 — DeepSORT Tracker
  ──────────────────────────────
  Wraps deep_sort_realtime to maintain person identities
  across frames.  Associates track IDs with recognized
  names/UIDs for display stability.
============================================================
"""

import logging
from typing import Optional

import numpy as np

logger = logging.getLogger("unisec.tracker")

try:
    from deep_sort_realtime.deepsort_tracker import DeepSort
    DEEPSORT_AVAILABLE = True
except ImportError:
    DEEPSORT_AVAILABLE = False
    logger.warning("deep_sort_realtime not installed — tracking disabled.")


class PersonTracker:
    """
    Thread-local DeepSORT instance.

    Usage:
        tracker = PersonTracker()
        tracks  = tracker.update(detections, frame)
        # detections: list of [x1,y1,x2,y2,conf]
    """

    def __init__(
        self,
        max_age:             int   = 30,
        min_hits:            int   = 3,
        iou_threshold:       float = 0.3,
        max_cosine_distance: float = 0.4,
    ):
        self.available = DEEPSORT_AVAILABLE
        self._id_map: dict[int, dict] = {}   # track_id → {uid, name, conf, method, age}

        if not DEEPSORT_AVAILABLE:
            return

        try:
            self._tracker = DeepSort(
                max_age=max_age,
                n_init=min_hits,
                nms_max_overlap=1.0,
                max_cosine_distance=max_cosine_distance,
                nn_budget=None,
                override_track_class=None,
                embedder="mobilenet",
                half=False,
                bgr=True,
                embedder_gpu=False,
            )
            logger.info("DeepSORT tracker initialized.")
        except Exception as e:
            logger.warning("DeepSORT init failed: %s — tracking disabled.", e)
            self.available = False

    def update(
        self,
        detections: list[dict],
        frame: np.ndarray,
    ) -> list[dict]:
        """
        Update tracker with new detections.

        detections: list of {x1, y1, x2, y2, confidence}
        Returns enriched tracks: {track_id, x1, y1, x2, y2,
                                   uid, name, confidence, method}
        """
        if not self.available:
            # Passthrough: treat each detection as its own "track"
            return [
                {**d, "track_id": i, "uid": None, "name": None,
                 "confidence": d.get("confidence", 0.5), "method": "det"}
                for i, d in enumerate(detections)
            ]

        # Build DeepSORT input: [[x1,y1,w,h], conf, class]
        ds_input = []
        for d in detections:
            x1, y1, x2, y2 = d["x1"], d["y1"], d["x2"], d["y2"]
            w = x2 - x1
            h = y2 - y1
            ds_input.append(([x1, y1, w, h], d["confidence"], "person"))

        try:
            raw_tracks = self._tracker.update_tracks(ds_input, frame=frame)
        except Exception as e:
            logger.debug("DeepSORT update error: %s", e)
            return []

        tracks = []
        for t in raw_tracks:
            if not t.is_confirmed():
                continue
            tid  = t.track_id
            ltrb = t.to_ltrb()
            x1, y1, x2, y2 = map(int, ltrb)

            # Keep identity cached in _id_map
            cached = self._id_map.get(tid, {})
            tracks.append({
                "track_id":   tid,
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "uid":        cached.get("uid"),
                "name":       cached.get("name"),
                "confidence": cached.get("confidence", 0.0),
                "method":     cached.get("method", "none"),
            })

        return tracks

    def associate_identity(
        self,
        track_id: int,
        uid:      Optional[str],
        name:     str,
        confidence: float,
        method:   str = "face",
    ):
        """
        Bind a recognized identity to a track ID.
        Called after face/ReID returns a confident match.
        """
        self._id_map[track_id] = {
            "uid":        uid,
            "name":       name,
            "confidence": confidence,
            "method":     method,
        }

    def get_identity(self, track_id: int) -> Optional[dict]:
        return self._id_map.get(track_id)

    def has_identity(self, track_id: int) -> bool:
        return track_id in self._id_map

    def clear_stale(self, active_ids: set[int]):
        """Remove identity cache entries for tracks that no longer exist."""
        stale = [tid for tid in self._id_map if tid not in active_ids]
        for tid in stale:
            del self._id_map[tid]
