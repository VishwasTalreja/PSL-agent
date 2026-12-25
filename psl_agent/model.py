"""Transformer sequence classifier with a cosine (normalised) output layer.

The cosine head keeps every class embedding on the unit sphere, so the
maximum cosine similarity is a meaningful "how close is this to any known
sign" score; that, plus the softmax probability, drives unknown-sign
rejection.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SignTransformer(nn.Module):
    def __init__(
        self,
        in_dim: int,
        num_classes: int,
        seq_len: int,
        d_model: int = 256,
        depth: int = 4,
        heads: int = 4,
        dropout: float = 0.2,
        scale: float = 30.0,
    ) -> None:
        super().__init__()
        self.config = dict(in_dim=in_dim, num_classes=num_classes, seq_len=seq_len, d_model=d_model,
                           depth=depth, heads=heads, dropout=dropout, scale=scale)
        self.input = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, d_model), nn.GELU(), nn.Dropout(dropout))
        self.pos = nn.Parameter(torch.zeros(1, seq_len, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, heads, d_model * 2, dropout, batch_first=True,
                                           activation="gelu", norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.embed = nn.Linear(d_model, d_model)
        self.weight = nn.Parameter(torch.randn(num_classes, d_model) * 0.02)
        self.scale = scale

    def embedding(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input(x) + self.pos[:, : x.shape[1]]
        h = self.encoder(h)
        h = self.norm(h.mean(dim=1))
        return F.normalize(self.embed(h), dim=-1)

    def cosine(self, x: torch.Tensor) -> torch.Tensor:
        """Cosine similarity of each input to every class, ``(B, num_classes)``."""
        return self.embedding(x) @ F.normalize(self.weight, dim=-1).t()

    def forward(self, x: torch.Tensor, labels: torch.Tensor | None = None, margin: float = 0.0) -> torch.Tensor:
        cos = self.cosine(x)
        if labels is not None and margin > 0:  # CosFace additive margin, training only
            cos = cos - margin * F.one_hot(labels, cos.shape[1]).to(cos.dtype)
        return cos * self.scale
