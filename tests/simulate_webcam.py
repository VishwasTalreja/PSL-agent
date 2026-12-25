"""Replay dictionary videos through the LIVE webcam code path under webcam-like
conditions, to separate pipeline bugs from framing / signer problems.

Conditions:
  full   : whole frame, 640x480 (4:3 centre crop), ~15 fps
  close  : tighter crop, like sitting close to a laptop camera
           (head + shoulders fill the frame, hands near the bottom edge)

Run:  python tests/simulate_webcam.py [n_words]
"""

from __future__ import annotations

import csv
import random
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from psl_agent import config  # noqa: E402
from psl_agent.landmarks import FrameLandmarker  # noqa: E402
from psl_agent.recognizer import Recognizer  # noqa: E402
from psl_agent.segmenter import StreamSegmenter  # noqa: E402


def crop(frame, mode):
    h, w = frame.shape[:2]
    if mode == "full":  # 4:3 centre crop
        cw = int(h * 4 / 3)
        x0 = (w - cw) // 2
        f = frame[:, x0 : x0 + cw]
    else:  # close: top 70% of height, 4:3
        ch = int(h * 0.70)
        cw = int(ch * 4 / 3)
        x0 = (w - cw) // 2
        f = frame[:ch, x0 : x0 + cw]
    return cv2.resize(f, (640, 480))


def run(path, rec, mode, fps_out=15.0):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 24
    step = fps / fps_out
    seg = StreamSegmenter(aspect=4 / 3, fps=fps_out)
    preds, i, nxt = [], 0, 0.0
    with FrameLandmarker() as lm:
        while True:
            ok, f = cap.read()
            if not ok:
                break
            if i >= nxt:
                nxt += step
                t = i / fps
                raw, _ = lm.process(crop(f, mode), int(t * 1000))
                done = seg.update(raw, t)
                if done:
                    preds.append(rec.predict(done[0], done[1]))
            i += 1
        done = seg.flush(i / fps)
        if done:
            preds.append(rec.predict(done[0], done[1]))
    return preds


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 25
    rec = Recognizer()
    with config.VIDEO_MANIFEST.open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["category_slug"] not in ("sentences",)]
    known = {c["word_id"] for c in rec.classes}
    rows = [r for r in rows if int(r["word_id"]) in known]
    random.Random(1).shuffle(rows)
    rows = rows[:n]
    for mode in ("full", "close"):
        segs = correct = accepted = none = 0
        reasons = {}
        for r in rows:
            preds = run(config.DATASET_DIR / r["video_path"], rec, mode)
            if not preds:
                none += 1
            for p in preds:
                segs += 1
                ok = p.best is not None and p.best.english.lower() == r["word_english"].lower()
                correct += ok
                accepted += p.accepted and ok
                if not p.accepted:
                    reasons[p.reason.split(" (")[0]] = reasons.get(p.reason.split(" (")[0], 0) + 1
        print(f"[{mode}] {len(rows)} videos, {segs} segments, {none} videos with NO segment | "
              f"top-1 correct {correct / max(1, segs):.0%} | correct AND accepted {accepted / max(1, segs):.0%} | "
              f"rejections: {reasons}")


if __name__ == "__main__":
    main()
