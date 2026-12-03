"""Certified architectures with no training penalty: Levels 3a and 3b."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import FieldModel
from .mlp import MLP, SpectralNormMLP


def _inv_softplus(y: float) -> torch.Tensor:
    return torch.log(torch.expm1(torch.tensor(float(y))))


class BoundedDriftLeak(FieldModel):
    """Level 3a: f = -Gamma x + b (.) tanh(MLP(x)).

    Bounded drift ||b (.) tanh(.)|| <= ||b||_2, so r(x) <= -gamma_min ||x||^2 + ||b|| ||x||.
    Certified absorbing radius ||b|| / gamma_min.
    """

    certified = True

    def __init__(self, n: int, hidden: int = 64, depth: int = 2, activation: str = "tanh",
                 b_init: float = 2.0):
        super().__init__()
        self.n = n
        self.net = MLP(n, n, hidden=hidden, depth=depth, activation=activation)
        self.log_gamma = nn.Parameter(torch.full((n,), -2.0))  # weak leak init (softplus(-2)~0.13)
        self.log_b = nn.Parameter(_inv_softplus(b_init) * torch.ones(n))

    def gamma(self):
        return F.softplus(self.log_gamma)

    def b(self):
        return F.softplus(self.log_b)

    def forward(self, x):
        return -self.gamma() * x + self.b() * torch.tanh(self.net(x))

    def absorbing_radius(self):
        with torch.no_grad():
            B = self.b().norm().item()
            gmin = self.gamma().min().item()
        return B / gmin


class DissipativeField(FieldModel):
    """Level 3b: f = g(x) - Gamma x, g spectral-normalized with Lip(g) <= L, gamma_min > L.

    r(x) <= -(gamma_min - L) ||x||^2 + ||g(0)|| ||x||.
    Certified absorbing radius ||g(0)|| / (gamma_min - L). Allows unbounded activations.
    """

    certified = True

    def __init__(self, n: int, hidden: int = 64, depth: int = 2, activation: str = "relu",
                 L: float = 0.6, eps: float = 1e-2, exact_sn: bool = False):
        super().__init__()
        self.n = n
        self.L = float(L)
        self.eps = float(eps)
        self.g = SpectralNormMLP(n, n, hidden=hidden, depth=depth, activation=activation, target_lip=L, exact=exact_sn)
        self.log_gamma = nn.Parameter(torch.full((n,), -2.0))  # weak leak init (softplus(-2)~0.13)

    def gamma(self):
        # gamma_min >= L + eps > L guaranteed
        return self.L + self.eps + F.softplus(self.log_gamma)

    def forward(self, x):
        return self.g(x) - self.gamma() * x

    def absorbing_radius(self):
        dev = next(self.parameters()).device
        with torch.no_grad():
            g0 = self.g(torch.zeros(1, self.n, device=dev)).norm().item()
            gmin = self.gamma().min().item()
        return g0 / (gmin - self.L)
