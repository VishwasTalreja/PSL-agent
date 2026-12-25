"""Video file -> list of sign predictions (used by the upload tab and tests)."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, List, Optional

import cv2

from .landmarks import FrameLandmarker
from .recognizer import Prediction, Recognizer
from .segmenter import StreamSegmenter

MAX_SIDE = 960  # downscale large videos: faster MediaPipe, same landmarks


def recognise_video(
    path: str | Path,
    recognizer: Recognizer,
    prob_threshold: Optional[float] = None,
    cos_threshold: Optional[float] = None,
    progress: Optional[Callable[[float], None]] = None,
) -> List[Prediction]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    seg = StreamSegmenter(aspect=(w / h) if w and h else 16 / 9, fps=fps)
    scale = min(1.0, MAX_SIDE / max(w, h)) if w and h else 1.0
    preds: List[Prediction] = []

    def handle(done):
        if done is None:
            return
        pts, mask, start, end = done
        p = recognizer.predict(pts, mask, prob_threshold=prob_threshold, cos_threshold=cos_threshold)
        p.start_s, p.end_s = start, end
        preds.append(p)

    i = 0
    with FrameLandmarker() as lm:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if scale < 1.0:
                frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            t = i / fps
            raw, _ = lm.process(frame, int(t * 1000))
            handle(seg.update(raw, t))
            i += 1
            if progress and total and i % 10 == 0:
                progress(min(1.0, i / total))
    handle(seg.flush(i / fps))
    cap.release()
    if progress:
        progress(1.0)
    return preds
