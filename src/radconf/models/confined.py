"""Structured gradient-plus-rotation fields: Level 2 (soft) and Level 3c (certified).

Both use an exactly-antisymmetric rotational block A(x) = (B(x) - B(x)^T) x, so
x^T A(x) = 0 and rotation never affects the radial field r(x). Both compute a
gradient-of-a-network inside forward (grad_in_forward=True): run on CPU or CUDA, not MPS.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import FieldModel
from .mlp import MLP, MatrixField, SmoothScalarNet


def _antisym_apply(B, x):
    W = B - B.transpose(1, 2)
    return torch.einsum("bij,bj->bi", W, x)


class StructuredField(FieldModel):
    """Level 2: f = -grad L_phi(x) + A(x) - Gamma x, L_phi a plain scalar net.

    Rotation is free (x^T A = 0). The penalty controls only the radial part of the
    potential: we want -x^T grad L_phi <= (gamma_min - alpha) ||x||^2 far out.
    """

    grad_in_forward = True

    def __init__(self, n: int, hidden: int = 64, depth: int = 2, activation: str = "tanh",
                 rot_hidden: int = 64, alpha: float = 0.1):
        super().__init__()
        self.n = n
        self.Lnet = MLP(n, 1, hidden=hidden, depth=depth, activation=activation)
        self.B = MatrixField(n, hidden=rot_hidden)
        self.log_gamma = nn.Parameter(torch.full((n,), -2.0))  # weak leak init
        self.alpha = float(alpha)

    def gamma(self):
        return F.softplus(self.log_gamma)

    def _grad_L(self, x):
        need = self.training
        with torch.enable_grad():
            if not x.requires_grad:
                x = x.requires_grad_(True)
            Lval = self.Lnet(x).sum()
            g = torch.autograd.grad(Lval, x, create_graph=need)[0]
        return g

    def forward(self, x):
        g = self._grad_L(x)
        A = _antisym_apply(self.B(x), x)
        return -g + A - self.gamma() * x

    def penalty(self, x):
        g = self._grad_L(x)
        r_grad = -(x * g).sum(1)  # -x^T grad L_phi
        gmin = self.gamma().min()
        thresh = (gmin - self.alpha) * (x ** 2).sum(1)
        return torch.relu(r_grad - thresh).mean()


class ConfinedGradPlusRotation(FieldModel):
    """Level 3c: f = -grad L_phi(x) + A(x) - Gamma x, with L_phi = psi(x) + (kappa/2)||x||^2,
    psi a certified smooth net (Lip(grad psi) <= ell), A exactly antisymmetric.

    r(x) <= -(gamma_min + kappa - ell) ||x||^2 + c0 ||x||, c0 = ||grad psi(0)||.
    Certified absorbing radius c0 / (gamma_min + kappa - ell), provided gamma_min + kappa > ell.
    """

    certified = True
    grad_in_forward = True

    def __init__(self, n: int, hidden_psi: int = 128, ell: float = 0.6, kappa: float = 0.6,
                 rot_hidden: int = 64, rot_scale: float = 1.0):
        super().__init__()
        self.n = n
        self.ell = float(ell)
        self.kappa = float(kappa)
        self.psi = SmoothScalarNet(n, hidden=hidden_psi, ell=ell)
        self.B = MatrixField(n, hidden=rot_hidden, scale=rot_scale)
        self.log_gamma = nn.Parameter(torch.full((n,), -2.0))  # weak leak init

    def gamma(self):
        return 0.05 + F.softplus(self.log_gamma)  # small floor keeps the certificate valid

    def _grad_Lphi(self, x):
        need = self.training
        with torch.enable_grad():
            if not x.requires_grad:
                x = x.requires_grad_(True)
            psi = self.psi(x).sum()
            grad_psi = torch.autograd.grad(psi, x, create_graph=need)[0]
        return grad_psi + self.kappa * x

    def forward(self, x):
        gL = self._grad_Lphi(x)
        A = _antisym_apply(self.B(x), x)
        return -gL + A - self.gamma() * x

    def absorbing_radius(self):
        dev = next(self.parameters()).device
        x0 = torch.zeros(1, self.n, device=dev, requires_grad=True)
        with torch.enable_grad():
            psi = self.psi(x0).sum()
            g0 = torch.autograd.grad(psi, x0)[0].norm().item()
        gmin = self.gamma().min().item()
        denom = gmin + self.kappa - self.ell
        return g0 / denom if denom > 0 else float("inf")
