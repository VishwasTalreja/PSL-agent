"""Data-pipeline and training progress, for the app's "Model & data" tab.

Everything here only reads files the pipeline already writes, so it is safe to
call while the scraper, feature extraction or training are running.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Optional

from . import config

STATUS_FILE = config.MODELS_DIR / "training_status.json"
CALIBRATION_FILE = config.MODELS_DIR / "calibration.json"


def _count_rows(path: Path, ok_only: bool = False) -> int:
    if not path.exists():
        return 0
    with path.open(encoding="utf-8", newline="") as f:
        rows = csv.DictReader(f)
        if ok_only:
            return len({(r.get("word_id"), r.get("variant")) for r in rows if r.get("status") == "ok"})
        return sum(1 for _ in rows)


def _read_json(path: Path) -> Optional[dict]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None  # missing, or being replaced right now


def pipeline_counts() -> dict:
    """Videos downloaded, videos with MediaPipe features, words and segments in the training set."""
    words = set()
    if config.VIDEO_MANIFEST.exists():
        with config.VIDEO_MANIFEST.open(encoding="utf-8", newline="") as f:
            words = {r["word_id"] for r in csv.DictReader(f) if r.get("word_id")}
    labels = _read_json(config.LABELS_FILE) or {}
    return {
        "videos": _count_rows(config.VIDEO_MANIFEST),
        "words": len(words),
        "features": _count_rows(config.FEATURES_MANIFEST, ok_only=True),
        "dataset_classes": len(labels.get("classes", [])),
        "dataset_segments": len(labels.get("segments", [])),
        "dataset_built": config.LABELS_FILE.stat().st_mtime if config.LABELS_FILE.exists() else None,
    }


def training_status() -> Optional[dict]:
    """Latest training_status.json, with ``stale`` set if a 'training' run stopped updating."""
    st = _read_json(STATUS_FILE)
    if st and st.get("state") in ("training", "calibrating"):
        st["stale"] = time.time() - st.get("updated", 0) > 15 * 60
    return st


def calibration() -> Optional[dict]:
    return _read_json(CALIBRATION_FILE)


def ago(ts: Optional[float]) -> str:
    if not ts:
        return "never"
    s = max(0, time.time() - ts)
    if s < 90:
        return f"{s:.0f} s ago"
    if s < 5400:
        return f"{s / 60:.0f} min ago"
    if s < 2 * 86400:
        return f"{s / 3600:.1f} h ago"
    return time.strftime("%d %b %Y", time.localtime(ts))
