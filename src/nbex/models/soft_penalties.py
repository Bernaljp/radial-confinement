"""Soft boundedness penalties: a term-by-term reading of the theorem's ingredients.

Port of an earlier implementation of six soft penalties. The scheme keeps the same generic
MLP field f_theta(x) and adds six differentiable soft surrogates for the
theorem's ingredients:

  inward     relu(x.f + alpha||x||^2 - beta)               == our Level-1 dissipativity
  growth     relu(||f|| - c1||x|| - c2)                     linear-growth bound on the field
  convex     relu(cos(x,f) + 0.05)                          scale-invariant "point inward"
  rotational relu(||f_tangent|| - c1||x|| - c2)             bound the tangential/circulation part
  damping    relu(x.f + damping_gamma||x||^2 - beta)        duplicate of inward (different rate)
  forcing    relu(||f(0)|| - bound)^2                       bound the constant term I

The scheme's tested ``bounded`` method turns on only inward (1e-2) and growth
(1e-3); the other four default to weight 0. We reproduce that as ``lcol`` and
also expose the full menu as ``lcolf``. Coefficient constants match the source
(alpha=1e-2, growth_c1=10, growth_c2=1, damping_gamma=1e-2, rotational_c1=2,
rotational_c2=1, forcing_bound=5).

Difference from the source setup, made explicit: it applies these penalties only to
training points with ||x|| above the 0.75-quantile of the training norms (inside
the data radius). Our trainer instead feeds freshly sampled far-field shell
points (0.3 R_op .. R_far), so ``mask_radius`` defaults to 0 (penalize every
provided sample) and the far-field coverage is stronger. This is the
same convention our L0/L1 models use, keeping the comparison fair.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .base import FieldModel
from .mlp import MLP


class SoftPenaltyField(FieldModel):
    certified = False
    grad_in_forward = False

    def __init__(self, n: int, hidden: int = 64, depth: int = 2, activation: str = "tanh",
                 *, w_inward: float = 1e-2, w_growth: float = 1e-3, w_convex: float = 0.0,
                 w_rotational: float = 0.0, w_damping: float = 0.0, w_forcing: float = 0.0,
                 alpha: float = 1e-2, beta: float = 0.0, growth_c1: float = 10.0,
                 growth_c2: float = 1.0, damping_gamma: float = 1e-2,
                 rotational_c1: float = 2.0, rotational_c2: float = 1.0,
                 forcing_bound: float = 5.0, mask_radius: float = 0.0):
        super().__init__()
        self.n = n
        self.net = MLP(n, n, hidden=hidden, depth=depth, activation=activation)
        self.w = {"inward": float(w_inward), "growth": float(w_growth),
                  "convex": float(w_convex), "rotational": float(w_rotational),
                  "damping": float(w_damping), "forcing": float(w_forcing)}
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.growth_c1 = float(growth_c1)
        self.growth_c2 = float(growth_c2)
        self.damping_gamma = float(damping_gamma)
        self.rotational_c1 = float(rotational_c1)
        self.rotational_c2 = float(rotational_c2)
        self.forcing_bound = float(forcing_bound)
        self.mask_radius = float(mask_radius)

    def forward(self, x):
        return self.net(x)

    def penalty(self, x):
        eps = 1e-8
        f = self.forward(x)
        norm = torch.linalg.norm(x, dim=1)
        f_norm = torch.linalg.norm(f, dim=1)
        dot = (x * f).sum(dim=1)
        mask = (norm > self.mask_radius).float()
        msum = mask.sum() + 1.0
        total = x.new_zeros(())

        if self.w["inward"]:
            v = F.relu(dot + self.alpha * norm.pow(2) - self.beta)
            total = total + self.w["inward"] * (mask * v).sum() / msum
        if self.w["growth"]:
            v = F.relu(f_norm - self.growth_c1 * norm - self.growth_c2)
            total = total + self.w["growth"] * v.mean()
        if self.w["convex"]:
            cos = dot / (norm * f_norm + eps)
            v = F.relu(cos + 0.05)
            total = total + self.w["convex"] * (mask * v).sum() / msum
        if self.w["rotational"]:
            radial_coeff = dot / (norm.pow(2) + eps)
            f_tan = f - radial_coeff.unsqueeze(1) * x
            tan_norm = torch.linalg.norm(f_tan, dim=1)
            v = F.relu(tan_norm - self.rotational_c1 * norm - self.rotational_c2)
            total = total + self.w["rotational"] * v.mean()
        if self.w["damping"]:
            v = F.relu(dot + self.damping_gamma * norm.pow(2) - self.beta)
            total = total + self.w["damping"] * (mask * v).sum() / msum
        if self.w["forcing"]:
            x0 = x.new_zeros(1, self.n)
            f0 = self.forward(x0)
            v = F.relu(torch.linalg.norm(f0, dim=1) - self.forcing_bound).pow(2)
            total = total + self.w["forcing"] * v.mean()
        return total
