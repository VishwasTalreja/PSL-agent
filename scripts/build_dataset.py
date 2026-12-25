"""Stage A: MediaPipe features for every downloaded video (parallel).
Stage B: split each video into its sign repetitions and save training segments.

Stage A reuses the dataset repo's own ``extract_sequence`` / ``time_warp`` and
writes the repo's own output format (``dataset/features/*.npy`` plus
``dataset_manifest_features.csv``), only spread across CPU processes, which
the repo's sequential script does not do. It is resumable in the same way.

Usage:
    python scripts/build_dataset.py            # both stages
    python scripts/build_dataset.py --skip-extract
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from psl_agent import config  # noqa: E402
from psl_agent.features import find_segments, prepare_segment  # noqa: E402
from psl_agent.landmarks import ef, raw_to_points  # noqa: E402

_OPTIONS = None


def _init_worker() -> None:
    global _OPTIONS
    from mediapipe.tasks.python.core import base_options as bo
    from mediapipe.tasks.python.vision.core import vision_task_running_mode as rm

    _OPTIONS = ef.mp_holistic_landmarker.HolisticLandmarkerOptions(
        base_options=bo.BaseOptions(model_asset_path=str(config.HOLISTIC_MODEL)),
        running_mode=rm.VisionTaskRunningMode.VIDEO,
        min_face_detection_confidence=0.5,
        min_face_landmarks_confidence=0.5,
        min_pose_detection_confidence=0.5,
        min_pose_landmarks_confidence=0.5,
        min_hand_landmarks_confidence=0.5,
    )


def _extract_one(row: dict) -> dict:
    """Mirror of the repo's FeatureExtractionPipeline._process_row (one video)."""
    word_id, variant = int(row["word_id"]), row["variation"]
    features_dir = config.DATASET_DIR / "features"
    orig_path = features_dir / f"feature_{word_id:04d}_{variant}_orig.npy"
    speed_path = features_dir / f"feature_{word_id:04d}_{variant}_speed.npy"
    base = {
        "word_id": word_id,
        "variant": variant,
        "word_english": row.get("word_english", ""),
        "category_slug": row.get("category_slug", ""),
        "source_video_path": row["video_path"],
    }
    try:
        seq = ef.extract_sequence(config.DATASET_DIR / row["video_path"], _OPTIONS)
        speed = ef.time_warp(seq, 0.65)
        np.save(orig_path, seq)
        np.save(speed_path, speed)
        return {**base, "orig_feature_path": orig_path.relative_to(config.DATASET_DIR).as_posix(),
                "orig_frame_count": seq.shape[0],
                "speed_feature_path": speed_path.relative_to(config.DATASET_DIR).as_posix(),
                "speed_frame_count": speed.shape[0], "status": "ok"}
    except Exception as exc:  # noqa: BLE001
        return {**base, "orig_feature_path": "", "orig_frame_count": 0, "speed_feature_path": "",
                "speed_frame_count": 0, "status": "failed", "_error": str(exc)}


def extract_all(workers: int) -> None:
    (config.DATASET_DIR / "features").mkdir(parents=True, exist_ok=True)
    ef.write_feature_schema(ef.Config(output_dir=config.DATASET_DIR))
    import logging

    ef.ensure_model_downloaded(config.HOLISTIC_MODEL, logging.getLogger("build"))
    with config.VIDEO_MANIFEST.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    done = set()
    if config.FEATURES_MANIFEST.exists():
        with config.FEATURES_MANIFEST.open(encoding="utf-8") as f:
            done = {(int(r["word_id"]), r["variant"]) for r in csv.DictReader(f) if r["status"] == "ok"}
    else:
        with config.FEATURES_MANIFEST.open("w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=ef.FEATURES_MANIFEST_FIELDS).writeheader()
    todo = [r for r in rows if (int(r["word_id"]), r["variation"]) not in done]
    print(f"Stage A: {len(rows)} videos in manifest, {len(done)} already extracted, {len(todo)} to do.")
    if not todo:
        return
    failed = 0
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool, \
            config.FEATURES_MANIFEST.open("a", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=ef.FEATURES_MANIFEST_FIELDS, extrasaction="ignore")
        futures = [pool.submit(_extract_one, r) for r in todo]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="extract", unit="video"):
            res = fut.result()
            if res["status"] != "ok":
                failed += 1
                print(f"  failed word_id={res['word_id']}: {res.get('_error')}")
            writer.writerow(res)
            out.flush()
    print(f"Stage A done, {failed} failed.")


def _aspect(video_path: Path) -> float:
    cap = cv2.VideoCapture(str(video_path))
    w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    cap.release()
    return float(w / h) if w and h else 16 / 9


def build_segments() -> None:
    with config.VIDEO_MANIFEST.open(encoding="utf-8") as f:
        meta = {(int(r["word_id"]), r["variation"]): r for r in csv.DictReader(f)}
    with config.FEATURES_MANIFEST.open(encoding="utf-8") as f:
        feats = [r for r in csv.DictReader(f) if r["status"] == "ok"]
    # Keep the latest ok row per (word, variant).
    feats = list({(int(r["word_id"]), r["variant"]): r for r in feats}.values())

    classes, class_index = [], {}
    pts_all, mask_all, seg_info = [], [], []
    no_segment = []
    for r in tqdm(sorted(feats, key=lambda r: (int(r["word_id"]), r["variant"])), desc="segments"):
        word_id = int(r["word_id"])
        m = meta.get((word_id, r["variant"]))
        if m is None:
            continue
        raw = np.load(config.DATASET_DIR / r["orig_feature_path"])
        points, mask = raw_to_points(raw, _aspect(config.DATASET_DIR / m["video_path"]))
        segs = find_segments(mask)
        prepared = []
        for s, e in segs:
            out = prepare_segment(points[s:e], mask[s:e])
            if out is not None:
                prepared.append((s, e, out))
        if not prepared:
            no_segment.append(f"{word_id} {m['word_english']}")
            continue
        if word_id not in class_index:
            class_index[word_id] = len(classes)
            classes.append({
                "word_id": word_id,
                "english": m["word_english"],
                "urdu": m["word_urdu"],
                "roman": m["word_roman"],
                "category": m["category_slug"],
            })
        for rep, (s, e, (p, mk)) in enumerate(prepared):
            pts_all.append(p)
            mask_all.append(mk)
            seg_info.append({"class": class_index[word_id], "word_id": word_id, "variant": r["variant"],
                             "rep": rep, "n_reps": len(prepared), "start": s, "end": e})

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(config.SEGMENTS_FILE, points=np.stack(pts_all), mask=np.stack(mask_all))
    config.LABELS_FILE.write_text(
        json.dumps({"classes": classes, "segments": seg_info, "no_segment": no_segment}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    reps = Counter(min(s["n_reps"], 4) for s in seg_info if s["rep"] == 0)
    print(f"Stage B: {len(classes)} classes, {len(seg_info)} segments. "
          f"Videos by repetitions found (4 = 4+): {dict(sorted(reps.items()))}. "
          f"{len(no_segment)} videos had no usable hand segment.")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles default to cp1252
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--skip-extract", action="store_true")
    args = ap.parse_args()
    if not args.skip_extract:
        extract_all(args.workers)
    build_segments()


if __name__ == "__main__":
    main()
