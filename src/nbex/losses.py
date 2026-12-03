"""Boundedness losses and far-field sampling.

Everything reduces to the radial scalar r(x) = x^T f(x) = d/dt (||x||^2 / 2).
Signatures follow the design note neuralode-boundedness.tex.
"""
from __future__ import annotations
from typing import Callable, Optional

import torch


def sample_shell(batch: int, n: int, R_min: float, R_max: float,
                 device=None, generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Uniform directions on S^{n-1} at radii uniform in [R_min, R_max]."""
    u = torch.randn(batch, n, device=device, generator=generator)
    u = u / u.norm(dim=1, keepdim=True).clamp_min(1e-12)
    rho = R_min + (R_max - R_min) * torch.rand(batch, 1, device=device, generator=generator)
    return rho * u


def radial_field(f: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor) -> torch.Tensor:
    """r(x) = x^T f(x), shape [B]."""
    fx = f(x)
    return (x * fx).sum(dim=1)


def radial_loss(f: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor,
                alpha: float = 0.0, beta: float = 0.0) -> torch.Tensor:
    """One-sided (hinge) penalty on r(x) + alpha||x||^2 - beta.

    alpha=beta=0 -> Level 0 (penalize any outward radial flow).
    alpha>0      -> Level 1 (uniform dissipativity, absorbing radius sqrt(beta/alpha)).
    """
    r = radial_field(f, x)
    residual = r + alpha * (x ** 2).sum(1) - beta
    return torch.relu(residual).mean()


def lyapunov_loss(V: Callable[[torch.Tensor], torch.Tensor],
                  f: Callable[[torch.Tensor], torch.Tensor],
                  x: torch.Tensor, alpha: float = 0.0,
                  c: Optional[float] = None) -> torch.Tensor:
    """Level 4: penalize relu(<grad V, f> + alpha) on the region {V >= c}."""
    x = x.detach().requires_grad_(True)
    with torch.enable_grad():
        Vx = V(x)
        if Vx.dim() > 1:
            Vx = Vx.squeeze(-1)
        gV = torch.autograd.grad(Vx.sum(), x, create_graph=True)[0]
    fx = f(x)
    descent = (gV * fx).sum(1) + alpha
    pen = torch.relu(descent)
    if c is not None:
        mask = (Vx.detach() >= c).float()
        return (pen * mask).sum() / mask.sum().clamp_min(1.0)
    return pen.mean()
