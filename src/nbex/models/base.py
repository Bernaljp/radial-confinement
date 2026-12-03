"""Base field model and the plain-MLP field (baselines + Levels 0/1)."""
from __future__ import annotations

import torch
import torch.nn as nn

from ..losses import radial_loss
from .mlp import MLP


class FieldModel(nn.Module):
    """A vector field f_theta: R^n -> R^n.

    Subclasses may override:
      - penalty(x): boundedness penalty on far-field samples (default 0).
      - absorbing_radius(): certified radius (default None = not certified).
    Class attributes:
      - certified: bool
      - grad_in_forward: bool (forward computes a gradient-of-net; needs CPU/CUDA, not MPS)
    """

    certified: bool = False
    grad_in_forward: bool = False

    def penalty(self, x: torch.Tensor) -> torch.Tensor:
        return x.new_zeros(())

    def absorbing_radius(self):
        return None


class PlainField(FieldModel):
    """f = MLP(x). Used by the unconstrained baseline, weight-decay control, and the
    soft-penalty Levels 0/1 (penalty_kind='radial')."""

    def __init__(self, n: int, hidden: int = 64, depth: int = 2, activation: str = "tanh",
                 penalty_kind: str = "none", alpha: float = 0.0, beta: float = 0.0):
        super().__init__()
        self.net = MLP(n, n, hidden=hidden, depth=depth, activation=activation)
        self.penalty_kind = penalty_kind
        self.alpha = float(alpha)
        self.beta = float(beta)

    def forward(self, x):
        return self.net(x)

    def penalty(self, x):
        if self.penalty_kind == "radial":
            return radial_loss(self.forward, x, self.alpha, self.beta)
        return x.new_zeros(())
