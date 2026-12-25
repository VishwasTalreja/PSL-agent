"""Streaming sign segmentation for webcam and uploaded video.

A sign starts when a hand is raised into the signing space and ends when the
hands go back to rest (out of frame or below the rest line) for a moment.
This matches how the PSL dictionary videos are recorded: the hands rest out
of frame between signs.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from . import config
from .landmarks import MASK_LH, MASK_POSE, MASK_RH, P_LH, P_POSE, P_RH, raw_to_points


class StreamSegmenter:
    def __init__(self, aspect: float, fps: float = 25.0, rest_line: float = 1.4,
                 end_gap_s: float = 0.25, max_len_s: float = 5.0) -> None:
        """
        Args:
            aspect: frame width / height.
            rest_line: a hand only counts as signing when its wrist is less
                than this many shoulder-widths below the shoulders, so hands
                resting on a desk in view of the camera are ignored.
            end_gap_s: hands must be at rest this long to end a sign.
            max_len_s: a segment is force-closed after this long.
        """
        self.aspect = aspect
        self.rest_line = rest_line
        self.end_gap_s = end_gap_s  # timing is in seconds, so any camera frame rate works
        self.max_len_s = max_len_s
        self._last_sign_t = 0.0
        self._pts: List[np.ndarray] = []
        self._mask: List[np.ndarray] = []
        self._idle = 0
        self._start_t = 0.0
        self._last_shoulders: Optional[Tuple[np.ndarray, float]] = None

    @property
    def active(self) -> bool:
        return bool(self._pts)

    def _signing(self, pts: np.ndarray, mask: np.ndarray) -> bool:
        if not (mask[MASK_LH] or mask[MASK_RH]):
            return False
        if mask[MASK_POSE]:
            sh = pts[P_POSE][:2, :2]
            width = float(np.linalg.norm(sh[0] - sh[1]))
            if width > 1e-4:
                self._last_shoulders = (sh.mean(axis=0), width)
        if self._last_shoulders is None:
            return True
        centre, width = self._last_shoulders
        limit = centre[1] + self.rest_line * width
        for present, part in ((mask[MASK_LH], P_LH), (mask[MASK_RH], P_RH)):
            if present and pts[part][0, 1] < limit:  # wrist above the rest line
                return True
        return False

    def update(self, raw_vector: np.ndarray, t_s: float):
        """Feed one frame. Returns ``(points, mask, start_s, end_s)`` when a sign ends."""
        pts, mask = raw_to_points(raw_vector[None], self.aspect)
        pts, mask = pts[0], mask[0]
        signing = self._signing(pts, mask)
        if signing:
            if not self._pts:
                self._start_t = t_s
            self._pts.append(pts)
            self._mask.append(mask)
            self._idle = 0
            self._last_sign_t = t_s
            if t_s - self._start_t >= self.max_len_s:
                return self._close(t_s)
        elif self._pts:
            self._idle += 1
            # Keep short dropouts inside the segment (hand detection flickers).
            self._pts.append(pts)
            m = mask.copy()
            m[MASK_LH] = m[MASK_RH] = False
            self._mask.append(m)
            if self._idle > config.GAP_FILL_FRAMES and t_s - self._last_sign_t >= self.end_gap_s:
                return self._close(t_s)
        return None

    def flush(self, t_s: float):
        return self._close(t_s) if self._pts else None

    def _close(self, t_s: float):
        n = len(self._pts) - self._idle  # drop the trailing rest frames
        pts, mask = np.stack(self._pts[:n]), np.stack(self._mask[:n])
        start = self._start_t
        self._pts, self._mask, self._idle = [], [], 0
        if n < config.MIN_SEGMENT_FRAMES:
            return None
        return pts, mask, start, t_s
