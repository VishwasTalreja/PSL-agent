"""Batched GPU augmentation of normalised landmark sequences.

The dictionary has (mostly) one signer per word, so the model only stays
robust to new people, cameras and speeds if training sees a wide range of
plausible variations of each recording.
"""

from __future__ import annotations

import math

import torch

from .landmarks import MASK_LH, MASK_RH, N_POINTS, P_FACE, P_LH, P_POSE, P_RH

# Point permutation for a left/right mirror.
_MIRROR = list(range(N_POINTS))
for a, b in [(0, 1), (2, 3), (4, 5)]:  # pose L/R shoulder, elbow, wrist
    _MIRROR[P_POSE.start + a], _MIRROR[P_POSE.start + b] = P_POSE.start + b, P_POSE.start + a
for a, b in [(1, 2), (3, 4)]:  # face anchors: lips, L eye, R eye, L brow, R brow
    _MIRROR[P_FACE.start + a], _MIRROR[P_FACE.start + b] = P_FACE.start + b, P_FACE.start + a
for i in range(21):
    _MIRROR[P_LH.start + i], _MIRROR[P_RH.start + i] = P_RH.start + i, P_LH.start + i
MIRROR_INDEX = torch.tensor(_MIRROR)


def temporal_sample(points, mask, out_len, train: bool):
    """Crop + non-linear time-warp + resample to ``out_len`` frames."""
    b, t = points.shape[:2]
    dev = points.device
    u = torch.linspace(0, 1, out_len, device=dev).expand(b, -1)
    if train:
        start = torch.rand(b, 1, device=dev) * 0.15
        end = 1 - torch.rand(b, 1, device=dev) * 0.15
        a = (torch.rand(b, 1, device=dev) - 0.5) * 0.5  # |a*pi| < 1 keeps it monotonic
        u = u + a * torch.sin(math.pi * u) / math.pi
        u = start + (end - start) * u
    pos = u * (t - 1)
    lo = pos.floor().long().clamp(0, t - 1)
    hi = (lo + 1).clamp(max=t - 1)
    w = (pos - lo.float())[..., None, None]
    bi = torch.arange(b, device=dev)[:, None]
    pts = points[bi, lo] * (1 - w) + points[bi, hi] * w
    m = mask[bi, pos.round().long().clamp(0, t - 1)]
    return pts, m


def _rot(theta):
    c, s = torch.cos(theta), torch.sin(theta)
    return torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)


def augment(points: torch.Tensor, mask: torch.Tensor, out_len: int, mirror_p: float = 0.5):
    """Apply the full random augmentation pipeline to a batch.

    Args:
        points: ``(B, T, N_POINTS, 3)`` normalised coordinates.
        mask: ``(B, T, 4)`` float part-presence flags.
    """
    b = points.shape[0]
    dev = points.device
    pts, m = temporal_sample(points, mask, out_len, train=True)
    pts = pts.clone()
    m = m.clone()

    # Mirror (handedness invariance: a left-handed signer mirrors the sign).
    flip = torch.rand(b, device=dev) < mirror_p
    if flip.any():
        idx = MIRROR_INDEX.to(dev)
        mp_ = pts[flip][:, :, idx]
        mp_[..., 0] = -mp_[..., 0]
        pts[flip] = mp_
        mm = m[flip]
        mm[:, :, [MASK_LH, MASK_RH]] = mm[:, :, [MASK_RH, MASK_LH]]
        m[flip] = mm

    # Global 2-D affine: rotation, scale, aspect stretch, shear, shift.
    theta = (torch.rand(b, device=dev) - 0.5) * math.radians(30)
    scale = 0.85 + torch.rand(b, device=dev) * 0.3
    stretch = 0.9 + torch.rand(b, device=dev) * 0.2
    shear = (torch.rand(b, device=dev) - 0.5) * 0.2
    A = _rot(theta) * scale[:, None, None]
    S = torch.eye(2, device=dev).repeat(b, 1, 1)
    S[:, 0, 0] = stretch
    S[:, 0, 1] = shear
    A = A @ S
    shift = (torch.rand(b, 1, 1, 2, device=dev) - 0.5) * 0.2
    pts[..., :2] = torch.einsum("bij,btpj->btpi", A, pts[..., :2]) + shift

    # Per-hand shape jitter around the wrist (rotation + size).
    for part in (P_LH, P_RH):
        hand = pts[:, :, part]
        wrist = hand[:, :, :1, :2]
        ht = (torch.rand(b, device=dev) - 0.5) * math.radians(30)
        hs = 0.9 + torch.rand(b, device=dev) * 0.2
        R = _rot(ht) * hs[:, None, None]
        hand_xy = torch.einsum("bij,btpj->btpi", R, hand[..., :2] - wrist) + wrist
        pts[:, :, part, :2] = hand_xy

    # Landmark noise.
    pts[..., :2] += torch.randn_like(pts[..., :2]) * 0.012
    pts[..., 2] += torch.randn_like(pts[..., 2]) * 0.02

    # Close framing (laptop webcam): the bottom of the image cuts through the
    # signing space, so a hand that goes below the cut is simply not seen.
    # Coordinates are in shoulder widths, y down, shoulders at y = 0.
    cut_on = torch.rand(b, device=dev) < 0.4
    cut = 0.3 + torch.rand(b, device=dev) * 1.2
    for part, mi in ((P_LH, MASK_LH), (P_RH, MASK_RH)):
        wrist_y = pts[:, :, part.start, 1]
        hidden = cut_on[:, None] & (wrist_y > cut[:, None])
        m[:, :, mi] = m[:, :, mi] * (~hidden).float()

    # Detection dropouts: individual hand frames and occasional face loss.
    drop = torch.rand(b, out_len, 2, device=dev) < 0.06
    m[:, :, [MASK_LH, MASK_RH]] = m[:, :, [MASK_LH, MASK_RH]] * (~drop).float()
    face_drop = torch.rand(b, 1, device=dev) < 0.1
    m[:, :, 1] = m[:, :, 1] * (~face_drop).float()
    return pts, m
