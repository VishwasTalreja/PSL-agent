"""Framing feedback and optional diagnostics for the live camera.

Diagnostics save only landmark numbers + predictions (never images or video)
to ``data/live_debug/`` so recognition problems can be analysed offline.
"""

from __future__ import annotations

import json
import time
from typing import Optional

import numpy as np

from . import config
from .recognizer import Prediction

DEBUG_DIR = config.ROOT / "data" / "live_debug"


def framing_tip(result, frame_w: int, frame_h: int) -> Optional[str]:
    """Return a short tip if the user's position makes signs hard to read."""
    if result is None or not result.pose_landmarks:
        return "🧍 Upper body not visible: sit back so your **head, shoulders and chest** are in view."
    lms = result.pose_landmarks
    ls, rs = lms[11], lms[12]
    width = abs(ls.x - rs.x) * frame_w / frame_h  # shoulder width relative to frame height
    if ls.y > 0.85 or rs.y > 0.85:
        return "⬇️ Your shoulders are at the bottom edge: raise the camera or sit back."
    if width > 0.6:
        return "↔️ You are too close: move back until your chest and hands fit in the frame."
    for hand in (result.left_hand_landmarks, result.right_hand_landmarks):
        if hand and hand[0].y > 0.97:
            return "✋ Your hand is leaving the bottom of the frame: sit back or sign a bit higher."
    return None


def save_segment(points: np.ndarray, mask: np.ndarray, pred: Prediction, aspect: float) -> str:
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    stem = time.strftime("%Y%m%d_%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}"
    np.savez_compressed(DEBUG_DIR / f"{stem}.npz", points=points, mask=mask, aspect=aspect)
    meta = {
        "accepted": pred.accepted,
        "reason": pred.reason,
        "cosine": pred.cosine,
        "frames": int(points.shape[0]),
        "hand_frames": int((mask[:, 2] | mask[:, 3]).sum()),
        "pose_frames": int(mask[:, 0].sum()),
        "top": [{"english": c.english, "p": c.probability} for c in pred.alternatives],
    }
    (DEBUG_DIR / f"{stem}.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return stem
