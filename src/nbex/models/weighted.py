"""Level 4b: a learned quadratic certificate (weighted and shifted norm).

Levels 0 to 2 all measure inwardness with the Euclidean radius, that is, they use
the fixed certificate V(x) = 1/2 ||x||^2. That is a statement about the pair
(field, norm): a system can be perfectly bounded and still have x.f > 0 on part of
every Euclidean sphere, in which case the Euclidean penalty asks the model for
something the target does not satisfy. The Lorenz system is of exactly this kind,
and becomes purely tangential once the norm is weighted and recentred.

This model therefore learns the certificate together with the field,

    V(x) = 1/2 (x - c)^T P (x - c),        P = U U^T + eps I  (>= 0), c learned,

and penalises the violation of the corresponding dissipativity condition

    (x - c)^T P f(x) + alpha (x - c)^T P (x - c) - beta  <=  0 .

Two degeneracies have to be blocked, since otherwise the certificate can satisfy
itself without constraining the field at all:

  * P -> 0 would make the penalty vanish. We fix the scale by normalising P to
    have trace n, which leaves the shape of the metric free but not its size.
  * c -> infinity would let the linear term dominate and be driven negative. We
    keep c near the operating region with a small quadratic cost.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import FieldModel
from .mlp import MLP


class WeightedCertField(FieldModel):
    certified = False
    grad_in_forward = False

    def __init__(self, n: int, hidden: int = 64, depth: int = 2, activation: str = "tanh",
                 *, alpha: float = 0.01, beta: float = 0.0, eps: float = 1e-3,
                 w_center: float = 1e-3, learn_center: bool = True,
                 learn_metric: bool = True):
        super().__init__()
        self.n = n
        self.net = MLP(n, n, hidden, depth, activation)
        # U is a full matrix; P = U U^T + eps I is symmetric positive definite.
        self.U = nn.Parameter(torch.eye(n) + 0.01 * torch.randn(n, n))
        self.c = nn.Parameter(torch.zeros(n))
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.eps = float(eps)
        self.w_center = float(w_center)
        self.learn_center = bool(learn_center)
        self.learn_metric = bool(learn_metric)

    def forward(self, x):
        return self.net(x)

    def metric(self):
        """P, normalised to trace n so it cannot shrink the penalty away."""
        if not self.learn_metric:
            return torch.eye(self.n, device=self.U.device, dtype=self.U.dtype)
        P = self.U @ self.U.T + self.eps * torch.eye(
            self.n, device=self.U.device, dtype=self.U.dtype)
        return self.n * P / (torch.diagonal(P).sum() + 1e-12)

    def center(self):
        return self.c if self.learn_center else torch.zeros_like(self.c)

    def penalty(self, x):
        P = self.metric()
        c = self.center()
        u = x - c                       # [B, n]
        Pu = u @ P                      # [B, n]  (P symmetric)
        f = self.forward(x)
        radial = (Pu * f).sum(dim=1)            # (x-c)^T P f(x)
        quad = (Pu * u).sum(dim=1)              # ||x-c||_P^2
        v = F.relu(radial + self.alpha * quad - self.beta).mean()
        return v + self.w_center * (c * c).sum()

    @torch.no_grad()
    def report(self):
        """Diagnostics: the learned metric and centre, for the report."""
        P = self.metric().cpu()
        return {"P": P.tolist(), "center": self.center().cpu().tolist(),
                "P_cond": float(torch.linalg.cond(P))}
