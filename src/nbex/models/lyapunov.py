"""Level 4: plain field with a co-learned Lyapunov function (weakest condition on f)."""
from __future__ import annotations

import torch
import torch.nn as nn

from ..losses import lyapunov_loss
from .base import FieldModel
from .mlp import MLP, ICNN


class LyapunovField(FieldModel):
    """f = MLP(x); V_eta(x) = ICNN(x) + (eps/2)||x||^2 (radially unbounded).

    Penalty relu(<grad V_eta, f> + alpha) on the region {V_eta >= c} certifies that
    the sublevel set {V_eta <= c} is absorbing (conditionally, if the penalty is driven to 0).
    """

    grad_in_forward = True  # penalty differentiates V; keep off MPS

    def __init__(self, n: int, hidden: int = 64, depth: int = 2, activation: str = "tanh",
                 V_hidden: int = 64, eps: float = 0.1, c: float = 0.5, alpha: float = 0.1):
        super().__init__()
        self.n = n
        self.f = MLP(n, n, hidden=hidden, depth=depth, activation=activation)
        self.icnn = ICNN(n, hidden=V_hidden, depth=2)
        self.eps = float(eps)
        self.c = float(c)
        self.alpha = float(alpha)

    def V(self, x):
        return self.icnn(x) + 0.5 * self.eps * (x ** 2).sum(1)

    def forward(self, x):
        return self.f(x)

    def penalty(self, x):
        return lyapunov_loss(self.V, self.forward, x, alpha=self.alpha, c=self.c)
