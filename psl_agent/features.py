"""Segmentation, body-relative normalisation, resampling and model features.

Shared by training (offline) and inference (webcam / upload), so the model
always sees exactly the same preprocessing.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import torch

from . import config
from .landmarks import MASK_FACE, MASK_LH, MASK_POSE, MASK_RH, N_POINTS, P_FACE, P_LH, P_POSE, P_RH

# --------------------------------------------------------------------------- #
# Segmentation: a sign = a stretch of frames where at least one hand is seen.
# In the PSL dictionary videos (and in normal signing) the hands drop out of
# frame / to rest between signs.
# --------------------------------------------------------------------------- #


def hands_active(mask: np.ndarray) -> np.ndarray:
    return mask[:, MASK_LH] | mask[:, MASK_RH]


def find_segments(
    mask: np.ndarray,
    gap_fill: int = config.GAP_FILL_FRAMES,
    min_len: int = config.MIN_SEGMENT_FRAMES,
) -> List[Tuple[int, int]]:
    """Return ``[(start, end_exclusive), ...]`` of hand-active stretches."""
    active = hands_active(mask).astype(bool).copy()
    n = len(active)
    # Fill short dropouts so a flickering hand detection does not split a sign.
    i = 0
    while i < n:
        if not active[i]:
            j = i
            while j < n and not active[j]:
                j += 1
            if 0 < i and j < n and (j - i) <= gap_fill:
                active[i:j] = True
            i = j
        else:
            i += 1
    segments, start = [], None
    for k, a in enumerate(active):
        if a and start is None:
            start = k
        elif not a and start is not None:
            if k - start >= min_len:
                segments.append((start, k))
            start = None
    if start is not None and n - start >= min_len:
        segments.append((start, n))
    return segments


# --------------------------------------------------------------------------- #
# Normalisation
# --------------------------------------------------------------------------- #

_PART_SLICES = [(P_POSE, MASK_POSE), (P_FACE, MASK_FACE), (P_LH, MASK_LH), (P_RH, MASK_RH)]


def _fill_missing(points: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Forward/back-fill each body part over frames where it was not detected,
    so temporal interpolation never blends real coordinates with zeros."""
    points = points.copy()
    for part, m in _PART_SLICES:
        present = mask[:, m]
        if not present.any():
            continue
        idx = np.where(present, np.arange(len(present)), -1)
        idx = np.maximum.accumulate(idx)
        first = int(np.argmax(present))
        idx[idx < 0] = first
        points[:, part] = points[idx, part]
    return points


def normalise_segment(points: np.ndarray, mask: np.ndarray) -> Optional[np.ndarray]:
    """Centre on the shoulder midpoint and scale by shoulder width.

    Returns ``None`` if the upper body (pose) was never detected, because
    the sign cannot then be placed relative to the signer's body.
    """
    if not mask[:, MASK_POSE].any():
        return None
    filled = _fill_missing(points, mask)
    pose = filled[mask[:, MASK_POSE], P_POSE]  # (t, 6, 3)
    l_sh, r_sh = pose[:, 0, :2], pose[:, 1, :2]
    centre = np.median((l_sh + r_sh) / 2.0, axis=0)
    scale = float(np.median(np.linalg.norm(l_sh - r_sh, axis=1)))
    if scale < 1e-4:
        return None
    out = filled.copy()
    out[..., :2] = (out[..., :2] - centre) / scale
    out[..., 2] = out[..., 2] / scale
    return out.astype(np.float32)


def resample(points: np.ndarray, mask: np.ndarray, length: int) -> Tuple[np.ndarray, np.ndarray]:
    """Linearly resample coordinates (nearest for masks) to ``length`` frames."""
    t = points.shape[0]
    src = np.linspace(0, t - 1, num=length)
    lo = np.floor(src).astype(int)
    hi = np.minimum(lo + 1, t - 1)
    w = (src - lo)[:, None, None].astype(np.float32)
    pts = points[lo] * (1 - w) + points[hi] * w
    m = mask[np.rint(src).astype(int)]
    return pts.astype(np.float32), m.astype(bool)


def prepare_segment(points: np.ndarray, mask: np.ndarray, length: int = config.STORE_LEN):
    """Full preprocessing of one raw segment -> fixed-length normalised arrays."""
    norm = normalise_segment(points, mask)
    if norm is None:
        return None
    return resample(norm, mask, length)


# --------------------------------------------------------------------------- #
# Model input features (torch, batched; runs on GPU during training)
# --------------------------------------------------------------------------- #

HAND_SIZE_REF = 9  # middle-finger MCP; wrist->MCP distance is the hand scale


def compute_features(points: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Build per-frame model features.

    Args:
        points: ``(B, T, N_POINTS, 3)`` normalised coordinates.
        mask: ``(B, T, 4)`` float part-presence flags.

    Returns:
        ``(B, T, FEATURE_SIZE)`` tensor:
        body-relative xy of all points | wrist-relative, size-normalised xyz
        of each hand (hand shape) | hand-present flags | velocity of body xy.
    """
    b, t = points.shape[:2]
    point_mask = torch.zeros(b, t, N_POINTS, 1, device=points.device, dtype=points.dtype)
    for part, m in _PART_SLICES:
        point_mask[:, :, part] = mask[:, :, m, None, None].expand(-1, -1, part.stop - part.start, 1)

    body = points[..., :2] * point_mask  # (B,T,53,2)

    local = []
    for part, m in ((P_LH, MASK_LH), (P_RH, MASK_RH)):
        hand = points[:, :, part]  # (B,T,21,3)
        rel = hand - hand[:, :, :1]
        size = rel[:, :, HAND_SIZE_REF, :2].norm(dim=-1).clamp_min(1e-3)[..., None, None]
        local.append((rel / size) * mask[:, :, m, None, None])
    local = torch.cat(local, dim=2)  # (B,T,42,3)

    vel = torch.zeros_like(body)
    vel[:, 1:] = (body[:, 1:] - body[:, :-1]) * point_mask[:, 1:] * point_mask[:, :-1]

    return torch.cat(
        [
            body.flatten(2),
            local.flatten(2),
            mask[:, :, [MASK_LH, MASK_RH]],
            vel.flatten(2) * 4.0,
        ],
        dim=-1,
    )


FEATURE_SIZE = N_POINTS * 2 + 42 * 3 + 2 + N_POINTS * 2
