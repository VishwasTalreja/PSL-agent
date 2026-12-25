"""End-to-end checks through the real video pipeline (MediaPipe -> segmenter -> model).

1. Unseen words: 'birds' dictionary videos (never trained on) must be
   rejected as unknown, not translated into some other word.
2. Known words, stitched into one clip: segmentation + recognition +
   sentence building. (These are training videos, so this checks the
   pipeline, not accuracy.)
3. The same clip mirrored (left-handed signer) through real MediaPipe.

Run:  python tests/test_end_to_end.py
"""

from __future__ import annotations

import csv
import sys
import tempfile
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from psl_agent import config  # noqa: E402
from psl_agent.pipeline import recognise_video  # noqa: E402
from psl_agent.recognizer import Recognizer  # noqa: E402
from psl_agent.sentence import build_sentence  # noqa: E402

UNSEEN = ROOT / "data" / "unseen_test"


def stitch(paths, out, mirror=False):
    writer = None
    for p in paths:
        cap = cv2.VideoCapture(str(p))
        while True:
            ok, f = cap.read()
            if not ok:
                break
            if mirror:
                f = cv2.flip(f, 1)
            if writer is None:
                writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), 24, (1280, 720))
            writer.write(cv2.resize(f, (1280, 720)))  # dictionary videos mix 720p and 1080p
        cap.release()
    writer.release()


def show(preds):
    for p in preds:
        word = p.best.english if p.best else "-"
        prob = p.best.probability if p.best else 0
        print(f"   {p.start_s:5.1f}-{p.end_s:5.1f}s  {'ACCEPT' if p.accepted else 'reject'}  "
              f"{word:<22} p={prob:.2f} cos={p.cosine:.2f}  {'' if p.accepted else p.reason}")


def main() -> int:
    rec = Recognizer()
    known_words = {c["english"].strip().lower() for c in rec.classes}
    failures = 0

    # 1. Unseen words ---------------------------------------------------------
    with (UNSEEN / "dataset_manifest.csv").open(encoding="utf-8") as f:
        unseen = [r for r in csv.DictReader(f) if r["word_english"].strip().lower() not in known_words]
    accepted = total = 0
    t0 = time.time()
    wrong = []
    for r in unseen:
        preds = recognise_video(UNSEEN / r["video_path"], rec)
        total += len(preds)
        for p in preds:
            if p.accepted:
                accepted += 1
                wrong.append(f"{r['word_english']} -> {p.best.english}")
    rate = accepted / max(1, total)
    print(f"[1] unseen words: {len(unseen)} videos, {total} signs, {accepted} wrongly accepted "
          f"({rate:.0%}) in {time.time() - t0:.0f}s")
    for w in wrong:
        print("    false accept:", w)
    if rate > 0.25:
        failures += 1

    # 2/3. Known words stitched, normal and mirrored ---------------------------
    with config.VIDEO_MANIFEST.open(encoding="utf-8") as f:
        rows = {r["word_english"]: r for r in csv.DictReader(f)}
    words = ["you", "drink", "water"]
    paths = [config.DATASET_DIR / rows[w]["video_path"] for w in words]
    for label, mirror in (("[2] known words", False), ("[3] known words, mirrored", True)):
        with tempfile.TemporaryDirectory() as td:
            clip = Path(td) / "clip.mp4"
            stitch(paths, clip, mirror)
            t0 = time.time()
            preds = recognise_video(clip, rec)
            dt = time.time() - t0
        got = [p.best.english for p in preds if p.accepted]
        sentence = build_sentence(preds, "english")
        print(f"{label}: signed {words} -> {sentence!r} ({len(preds)} segments, {dt:.0f}s)")
        print(f"    roman: {build_sentence(preds, 'roman')!r}   urdu: {build_sentence(preds, 'urdu')!r}")
        show(preds)
        if [w.lower() for w in dict.fromkeys(got)] != [w.lower() for w in words]:
            failures += 1
            print("    MISMATCH")

    print("RESULT:", "PASS" if failures == 0 else f"{failures} check(s) failed")
    return failures


if __name__ == "__main__":
    raise SystemExit(main())
