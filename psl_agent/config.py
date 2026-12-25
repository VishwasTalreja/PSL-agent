"""Central paths and hyper-parameters for the PSL agent."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# The cloned dataset repository (Mustafahubs/psl-sign-language-dataset).
DATASET_REPO = ROOT / "psl_dataset"
DATASET_DIR = DATASET_REPO / "dataset"
VIDEO_MANIFEST = DATASET_DIR / "dataset_manifest.csv"
FEATURES_MANIFEST = DATASET_DIR / "dataset_manifest_features.csv"
HOLISTIC_MODEL = DATASET_REPO / "models" / "holistic_landmarker.task"

# Our own artifacts.
PROCESSED_DIR = ROOT / "data" / "processed"
SEGMENTS_FILE = PROCESSED_DIR / "segments.npz"
LABELS_FILE = PROCESSED_DIR / "labels.json"
MODELS_DIR = ROOT / "models"
CHECKPOINT = MODELS_DIR / "psl_transformer.pt"

# Sequence handling.
STORE_LEN = 96      # every segment is stored resampled to this many frames
MODEL_LEN = 48      # the model sees this many frames
MIN_SEGMENT_FRAMES = 8
GAP_FILL_FRAMES = 4  # hand dropouts shorter than this do not split a segment
