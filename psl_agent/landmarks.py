"""MediaPipe Holistic wrapper.

The per-frame feature layout is taken directly from the dataset repository's
``scripts/extract_features.py`` (``build_frame_vector``), so live webcam and
uploaded-video features are byte-for-byte the same format as the training
features. Nothing about the layout is redefined here.
"""

from __future__ import annotations

import os
import sys
from typing import Optional, Tuple

os.environ.setdefault("GLOG_minloglevel", "2")       # quieten MediaPipe / LiteRT C++ logs
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import cv2
import mediapipe as mp
import numpy as np

from . import config

sys.path.insert(0, str(config.DATASET_REPO / "scripts"))
import extract_features as ef  # noqa: E402  (dataset repo module)

from mediapipe.tasks.python.core import base_options as base_options_lib  # noqa: E402
from mediapipe.tasks.python.vision.core import vision_task_running_mode as running_mode_lib  # noqa: E402

FEATURE_DIM = ef.FEATURE_DIM
N_POSE = len(ef.POSE_LANDMARK_INDICES)          # 6: L/R shoulder, elbow, wrist
N_FACE = len(ef.FACE_LANDMARK_INDICES)          # curated lips/eyes/brows subset
N_HAND = ef.HAND_LANDMARK_COUNT                 # 21
C = ef.CHANNELS_PER_POINT                       # x, y, z, visibility

POSE_START = 0
FACE_START = POSE_START + N_POSE * C
LH_START = FACE_START + N_FACE * C
RH_START = LH_START + N_HAND * C

# Face anchors: centroid of each facial-grammar group, as positions inside the
# repo's sorted FACE_LANDMARK_INDICES list.
_FACE_POS = {idx: i for i, idx in enumerate(ef.FACE_LANDMARK_INDICES)}
_FACE_GROUPS = [
    ef.mp_face_landmarker.FaceLandmarksConnections.FACE_LANDMARKS_LIPS,
    ef.mp_face_landmarker.FaceLandmarksConnections.FACE_LANDMARKS_LEFT_EYE,
    ef.mp_face_landmarker.FaceLandmarksConnections.FACE_LANDMARKS_RIGHT_EYE,
    ef.mp_face_landmarker.FaceLandmarksConnections.FACE_LANDMARKS_LEFT_EYEBROW,
    ef.mp_face_landmarker.FaceLandmarksConnections.FACE_LANDMARKS_RIGHT_EYEBROW,
]
FACE_ANCHOR_GROUPS = [
    sorted({_FACE_POS[i] for c in group for i in (c.start, c.end)}) for group in _FACE_GROUPS
]
N_FACE_ANCHORS = len(FACE_ANCHOR_GROUPS)

# Point layout of the compact representation used by the model.
P_POSE = slice(0, N_POSE)
P_FACE = slice(N_POSE, N_POSE + N_FACE_ANCHORS)
P_LH = slice(P_FACE.stop, P_FACE.stop + N_HAND)
P_RH = slice(P_LH.stop, P_LH.stop + N_HAND)
N_POINTS = P_RH.stop  # 53
MASK_POSE, MASK_FACE, MASK_LH, MASK_RH = range(4)


def raw_to_points(raw: np.ndarray, aspect: float) -> Tuple[np.ndarray, np.ndarray]:
    """Convert repo-format frame vectors to compact points + part masks.

    Args:
        raw: ``(T, FEATURE_DIM)`` array from ``build_frame_vector``.
        aspect: frame width / height. MediaPipe x and y are normalised to the
            image width and height separately; multiplying x by the aspect
            ratio makes the coordinates isotropic, so 16:9 dictionary videos
            and 4:3 webcams agree.

    Returns:
        ``points`` of shape ``(T, N_POINTS, 3)`` and ``mask`` of shape
        ``(T, 4)`` flagging whether pose / face / left hand / right hand were
        detected in each frame.
    """
    t = raw.shape[0]
    pose = raw[:, POSE_START:FACE_START].reshape(t, N_POSE, C)
    face = raw[:, FACE_START:LH_START].reshape(t, N_FACE, C)
    lh = raw[:, LH_START:RH_START].reshape(t, N_HAND, C)
    rh = raw[:, RH_START:].reshape(t, N_HAND, C)

    face_anchor = np.stack([face[:, g, :3].mean(axis=1) for g in FACE_ANCHOR_GROUPS], axis=1)
    points = np.concatenate([pose[..., :3], face_anchor, lh[..., :3], rh[..., :3]], axis=1).astype(np.float32)
    points[..., 0] *= aspect

    mask = np.stack(
        [
            np.abs(pose[..., :2]).sum(axis=(1, 2)) > 0,
            np.abs(face[..., :2]).sum(axis=(1, 2)) > 0,
            np.abs(lh[..., :2]).sum(axis=(1, 2)) > 0,
            np.abs(rh[..., :2]).sum(axis=(1, 2)) > 0,
        ],
        axis=1,
    )
    return points, mask


def create_landmarker(running_mode: str = "video"):
    """Create a MediaPipe Holistic Landmarker with the repo's model bundle."""
    import logging

    ef.ensure_model_downloaded(config.HOLISTIC_MODEL, logging.getLogger("psl_agent"))
    mode = {
        "video": running_mode_lib.VisionTaskRunningMode.VIDEO,
        "image": running_mode_lib.VisionTaskRunningMode.IMAGE,
    }[running_mode]
    options = ef.mp_holistic_landmarker.HolisticLandmarkerOptions(
        base_options=base_options_lib.BaseOptions(model_asset_path=str(config.HOLISTIC_MODEL)),
        running_mode=mode,
        min_face_detection_confidence=0.5,
        min_face_landmarks_confidence=0.5,
        min_pose_detection_confidence=0.5,
        min_pose_landmarks_confidence=0.5,
        min_hand_landmarks_confidence=0.5,
    )
    return ef.mp_holistic_landmarker.HolisticLandmarker.create_from_options(options)


class FrameLandmarker:
    """Streams frames (webcam or file) through Holistic in VIDEO mode."""

    def __init__(self) -> None:
        self._landmarker = create_landmarker("video")
        self._last_ts = -1

    def process(self, frame_bgr: np.ndarray, timestamp_ms: int):
        """Return ``(raw_vector, result)`` for one BGR frame."""
        timestamp_ms = max(int(timestamp_ms), self._last_ts + 1)  # must strictly increase
        self._last_ts = timestamp_ms
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, timestamp_ms)
        return ef.build_frame_vector(result), result

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> "FrameLandmarker":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


_HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
               (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]


def draw_landmarks(frame_bgr: np.ndarray, result: Optional[object]) -> np.ndarray:
    """Draw hands and upper-body pose onto a copy of the frame."""
    out = frame_bgr.copy()
    if result is None:
        return out
    h, w = out.shape[:2]

    def pt(lm):
        return int(lm.x * w), int(lm.y * h)

    if result.pose_landmarks:
        idx = ef.POSE_LANDMARK_INDICES
        lms = result.pose_landmarks
        for a, b in [(0, 1), (0, 2), (2, 4), (1, 3), (3, 5)]:
            cv2.line(out, pt(lms[idx[a]]), pt(lms[idx[b]]), (200, 200, 200), 2)
    for hand, colour in ((result.left_hand_landmarks, (80, 200, 80)), (result.right_hand_landmarks, (80, 140, 255))):
        if hand:
            for a, b in _HAND_EDGES:
                cv2.line(out, pt(hand[a]), pt(hand[b]), colour, 2)
            for lm in hand:
                cv2.circle(out, pt(lm), 3, colour, -1)
    return out
