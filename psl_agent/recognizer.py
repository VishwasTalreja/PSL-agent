"""Segment -> sign prediction, with honest unknown-sign rejection."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from . import config
from .augment import temporal_sample
from .features import compute_features, prepare_segment
from .model import SignTransformer


@dataclass
class Candidate:
    english: str
    urdu: str
    roman: str
    category: str
    probability: float


@dataclass
class Prediction:
    accepted: bool
    reason: str                      # "ok" / why it was rejected
    best: Optional[Candidate]        # top candidate, even when rejected (shown, never used in text)
    alternatives: List[Candidate] = field(default_factory=list)
    cosine: float = 0.0
    start_s: float = 0.0
    end_s: float = 0.0


class Recognizer:
    def __init__(self, checkpoint=config.CHECKPOINT, device: Optional[str] = None) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(checkpoint, map_location=self.device, weights_only=False)
        self.model = SignTransformer(**ckpt["model_config"]).to(self.device).eval()
        self.model.load_state_dict(ckpt["state_dict"])
        self.classes: List[Dict] = ckpt["classes"]
        self.thresholds: Dict[str, float] = ckpt["thresholds"]
        self.calibration: Dict = ckpt.get("calibration", {})
        calib_file = config.MODELS_DIR / "calibration.json"
        if calib_file.exists():  # latest calibration run wins
            import json

            self.calibration = json.loads(calib_file.read_text())
            self.thresholds = self.calibration.get("thresholds", self.thresholds)
        self.categories = sorted({c["category"] for c in self.classes})
        self._cat = np.array([c["category"] for c in self.classes])
        self._allowed = torch.ones(len(self.classes), dtype=torch.bool, device=self.device)
        # Several dictionary entries can share the same written word (e.g. a
        # word listed in two categories, or regional variants): their
        # probabilities are merged so they do not compete with each other.
        keys = {}
        self._group = torch.tensor(
            [keys.setdefault(c["english"].strip().lower(), len(keys)) for c in self.classes], device=self.device
        )
        self._n_groups = len(keys)
        self._group_rep = {}
        for i, c in enumerate(self.classes):
            self._group_rep.setdefault(int(self._group[i]), i)

    def set_vocabulary(self, categories: Optional[Iterable[str]]) -> int:
        """Restrict predictions to the chosen categories (None = everything)."""
        if not categories:
            self._allowed[:] = True
        else:
            allowed = np.isin(self._cat, list(categories))
            self._allowed = torch.from_numpy(allowed).to(self.device)
        return int(self._allowed.sum())

    @torch.no_grad()
    def predict(self, points: np.ndarray, mask: np.ndarray, prob_threshold: Optional[float] = None,
                cos_threshold: Optional[float] = None, top_k: int = 3) -> Prediction:
        tp = self.thresholds["prob"] if prob_threshold is None else prob_threshold
        tc = self.thresholds["cosine"] if cos_threshold is None else cos_threshold
        if points.shape[0] < config.MIN_SEGMENT_FRAMES:
            return Prediction(False, "too short", None)
        prepared = prepare_segment(points, mask)
        if prepared is None:
            return Prediction(False, "upper body not visible", None)
        p, m = (torch.from_numpy(a).to(self.device)[None] for a in prepared)
        p, m = temporal_sample(p, m.float(), config.MODEL_LEN, train=False)
        cos = self.model.cosine(compute_features(p, m))[0].float()
        cos = cos.masked_fill(~self._allowed, -1.0)
        prob = F.softmax(cos * self.model.scale, dim=0)
        grouped = torch.zeros(self._n_groups, device=self.device).index_add_(0, self._group, prob)
        best_cos = float(cos.max())
        k = min(top_k, self._n_groups)
        values, groups = grouped.topk(k)
        cands = []
        for v, g in zip(values.tolist(), groups.tolist()):
            c = self.classes[self._group_rep[g]]
            cands.append(Candidate(c["english"], c["urdu"], c["roman"], c["category"], v))
        best = cands[0]
        if best.probability < tp:
            return Prediction(False, f"low confidence ({best.probability:.0%} < {tp:.0%})", best, cands, best_cos)
        if best_cos < tc:
            return Prediction(False, f"not close to any known sign (similarity {best_cos:.2f} < {tc:.2f})",
                              best, cands, best_cos)
        return Prediction(True, "ok", best, cands, best_cos)
