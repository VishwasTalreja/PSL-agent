"""Find the PSL dictionary reference video(s) for a word, so users can learn how to sign it."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List

from . import config


def load_reference_videos() -> Dict[str, List[Path]]:
    """Map lower-cased English label -> existing dictionary video files (all variants)."""
    out: Dict[str, List[Path]] = {}
    if not config.VIDEO_MANIFEST.exists():
        return out
    with open(config.VIDEO_MANIFEST, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            path = config.DATASET_DIR / row["video_path"]
            if path.exists():
                out.setdefault(row["word_english"].strip().lower(), []).append(path)
    return out
