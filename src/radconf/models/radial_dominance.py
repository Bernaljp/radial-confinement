"""Radial-dominance penalty on a plain MLP field (the theorem's radial-dominance inequality).

    penalty = mean over samples with ||x - c|| >= R0 of  relu(residual(x)),
    residual = (x - c)^T f(x) - (-C ||x - c||^q + D ||x - c||^p + E)   [optionally rate-normalised]

The constants (c, C, D, E, p, q, R0) are injected by the trainer, either from the true
system (``oracle``) or from the training data (``data``); see radconf/radial_dominance.py.
The field itself is identical to the unconstrained baseline, so any difference in the
results is due to the penalty alone.

Optional learned centre: c is a parameter initialised at the given centre and anchored to
it by w_center * ||c - c_init||^2 / R_ref^2, which blocks the drift-to-infinity degeneracy.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import FieldModel
from .mlp import MLP
from ..radial_dominance import residual_torch


class RadialDominanceField(FieldModel):
    certified = False
    grad_in_forward = False

    def __init__(self, n: int, hidden: int = 64, depth: int = 2, activation: str = "tanh", *,
                 x0=None, C: float = 0.1, D: float = 0.0, E: float = 0.0, p: float = 1.0,
                 q: float = 2.0, R0: float = 0.0, normalize: bool = False, R_ref: float = 1.0,
                 learn_center: bool = False, w_center: float = 0.05):
        super().__init__()
        self.n = n
        # the MLP is built first so its initialisation matches PlainField under the same seed
        self.net = MLP(n, n, hidden=hidden, depth=depth, activation=activation)
        c = torch.as_tensor(x0 if x0 is not None else [0.0] * n, dtype=torch.float32)
        self.register_buffer("c_init", c.clone())
        self.learn_center = bool(learn_center)
        if self.learn_center:
            self.c = nn.Parameter(c.clone())
        else:
            self.register_buffer("c", c.clone())
        self.K = dict(C=float(C), D=float(D), E=float(E), p=float(p), q=float(q), R0=float(R0))
        self.normalize = bool(normalize)
        self.R_ref = float(R_ref)
        self.w_center = float(w_center)

    def forward(self, x):
        return self.net(x)

    def center(self):
        return self.c

    def penalty(self, x):
        y = x - self.c
        res, outside = residual_torch(y, self.forward(x), self.K, self.normalize, self.R_ref)
        m = outside.float()
        v = (F.relu(res) * m).sum() / m.sum().clamp_min(1.0)
        if self.learn_center:
            v = v + self.w_center * ((self.c - self.c_init) ** 2).sum() / (self.R_ref ** 2)
        return v

    @torch.no_grad()
    def violation_fraction(self, x):
        y = x - self.c
        res, outside = residual_torch(y, self.forward(x), self.K, self.normalize, self.R_ref)
        return float((res[outside] > 0).float().mean()) if outside.any() else 0.0
