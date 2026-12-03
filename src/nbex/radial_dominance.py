"""The radial-dominance theorem as a training signal.

Theorem (general form). For Y = X - X0, if there are C > 0, D, E >= 0 and
0 <= p < q with

    Y^T F(X) <= -C ||Y||^q + D ||Y||^p + E        whenever ||Y|| >= R0,

then every trajectory of dX/dt = F(X) is bounded.

This module provides the two ways of choosing (X0, C, D, E, p, q, R0) that the
experiments compare:

* ``oracle_constants``: the analytic constants derived from the TRUE system, exactly as
  derived in the paper's appendices (the "oracle" protocol). Available only for systems with
  a derivation (Hopf, double well, linear spiral, Lorenz, Sompolinsky). Van der Pol has
  none, because it admits no quadratic certificate at all.
* ``data_constants``: constants a practitioner can compute from the training trajectories
  alone (the "after" protocol): centre = data centroid, q = 2, p = 1, E = 0, C = a small
  fraction of the data's own contraction-rate scale, and D chosen so that the bound only
  binds beyond kappa times the data radius.

The residual is LHS - RHS, so a violation is residual > 0. With ``normalize`` the residual
is divided by ||Y||^2 + (0.1 R_ref)^2, which turns it into a radial growth rate
(d/dt log||Y||), a unit that is comparable across systems of very different scale.
"""
from __future__ import annotations
from typing import Dict, Optional

import numpy as np
import torch


def _somp_constants():
    from .systems import _SOMP_W, _SOMP_N, _SOMP_GAMMA
    Wn = float(np.linalg.norm(_SOMP_W, ord=2))
    # h^T(-gamma h + W tanh h) <= -gamma||h||^2 + ||h|| ||W|| ||tanh h|| <= ... + sqrt(N)||W|| ||h||
    return dict(x0=[0.0] * _SOMP_N, C=float(_SOMP_GAMMA), D=float(np.sqrt(_SOMP_N) * Wn),
                E=0.0, p=1.0, q=2.0, R0=0.0, source="sqrt(N)*||W||_2 bound (tanh bounded by 1)")


def oracle_constants(system_name: str) -> Optional[Dict]:
    """Analytic radial-dominance constants of the true system, or None if none exist."""
    base = system_name.split(":")[1] if system_name.startswith("S6") and ":" in system_name else system_name
    if base == "S1":   # linear spiral: x.F = -0.15 r^2
        return dict(x0=[0.0, 0.0], C=0.15, D=0.0, E=0.0, p=1.0, q=2.0, R0=0.0, source="exact")
    if base == "S3":   # Hopf lam=0.5, mu=1: x.F = 0.5 r^2 - r^4 (equality)
        return dict(x0=[0.0, 0.0], C=1.0, D=0.5, E=0.0, p=2.0, q=4.0, R0=0.0, source="exact (equality)")
    if base == "S4":   # double well + rotation, leak 0.1: x.F = -r^4 + 0.9 r^2 (equality)
        return dict(x0=[0.0, 0.0], C=1.0, D=0.9, E=0.0, p=2.0, q=4.0, R0=0.0, source="exact (equality)")
    if base == "S5":   # Lorenz, centre (0,0,sigma+rho): -sigma x^2 - y^2 - beta w^2 - beta a w
        sigma, rho, beta = 10.0, 28.0, 8.0 / 3.0
        a = sigma + rho
        return dict(x0=[0.0, 0.0, a], C=min(sigma, 1.0, beta), D=beta * a, E=0.0, p=1.0, q=2.0,
                    R0=0.0, source="shifted centre (0,0,sigma+rho)")
    if base == "S7":
        return _somp_constants()
    return None  # S2 Van der Pol: no certificate of this form


def data_constants(train_X: np.ndarray, dt: float, c_frac: float = 0.1, kappa: float = 1.5) -> Dict:
    """Constants computable from the training trajectories only (no access to the true field).

    centre   c0     = mean of all training states
    R_data          = max_i ||x_i - c0||
    rate     nu     = median ||dx/dt|| (finite differences) / R_data   (the data's own timescale)
    C = c_frac * nu,  q = 2,  p = 1,  E = 0,  D = C * kappa * R_data
    so the RHS -C r^2 + D r is negative exactly for r > kappa * R_data.
    """
    X = np.asarray(train_X, dtype=np.float64)
    n = X.shape[-1]
    flat = X.reshape(-1, n)
    c0 = flat.mean(0)
    R_data = float(np.linalg.norm(flat - c0, axis=1).max())
    v = (X[:, 1:] - X[:, :-1]) / dt
    speed = float(np.median(np.linalg.norm(v.reshape(-1, n), axis=1)))
    nu = speed / max(R_data, 1e-8)
    C = float(c_frac * nu)
    return dict(x0=c0.tolist(), C=C, D=float(C * kappa * R_data), E=0.0, p=1.0, q=2.0, R0=0.0,
                R_data=R_data, rate_scale=nu, c_frac=float(c_frac), kappa=float(kappa),
                source="data-driven")


def bound_radius(K: Dict) -> float:
    """R* = largest r >= 0 with -C r^q + D r^p + E >= 0 (the RHS is negative beyond it).

    The theorem's ultimate bound is max(R0, R*). The RHS is unimodal on r > 0, so a
    bracketing bisection on [0, r_hi] finds the last sign change."""
    C, D, E, p, q = K["C"], K["D"], K["E"], K["p"], K["q"]
    g = lambda r: -C * r ** q + D * r ** p + E
    hi = 1.0
    while g(hi) >= 0:
        hi *= 2.0
    lo = 0.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if g(mid) >= 0:
            lo = mid
        else:
            hi = mid
    return float(max(lo, K.get("R0", 0.0)))


def residual_torch(y: torch.Tensor, f: torch.Tensor, K: Dict, normalize: bool = False,
                   R_ref: float = 1.0):
    """residual = y.f - (-C r^q + D r^p + E), optionally divided by r^2 + (0.1 R_ref)^2.

    Returns (residual [B], outside-R0 mask [B] bool)."""
    r = torch.linalg.norm(y, dim=1)
    lhs = (y * f).sum(1)
    rhs = -K["C"] * r.pow(K["q"]) + K["D"] * r.pow(K["p"]) + K["E"]
    res = lhs - rhs
    if normalize:
        res = res / (r * r + (0.1 * R_ref) ** 2)
    return res, r >= K["R0"]


def oracle_diagnostics(model, system, device, n_samples: int = 2000, seed: int = 4321) -> Dict:
    """How well a trained field satisfies the TRUE system's radial-dominance inequality.

    Measured around the oracle centre on radii where the inequality actually BINDS:
    [max(R_far_lo, 1.2 R*), max(R_far_hi, 2.4 R*)], R* = bound_radius(K). (For Lorenz the
    analytic R* = 101 lies beyond the whole extrapolation test region, so testing on the
    extrapolation radii alone would be vacuous.) Reported for every model, so baselines
    and penalties can be compared on theorem satisfaction itself.
    """
    K = oracle_constants(system.name)
    if K is None:
        return {}
    from .losses import sample_shell
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    n = system.n
    Rs = bound_radius(K)
    lo = max(system.meta["R_far_lo"], 1.2 * Rs)
    hi = max(system.meta["R_far_hi"], 2.4 * Rs)
    y = sample_shell(n_samples, n, lo, hi, generator=g).to(device)
    x0 = torch.as_tensor(K["x0"], dtype=y.dtype, device=device)
    x = x0 + y
    if getattr(model, "grad_in_forward", False):
        with torch.enable_grad():
            f = model(x.clone().requires_grad_(True)).detach()
    else:
        with torch.no_grad():
            f = model(x)
    res_n, _ = residual_torch(y, f, K, normalize=True, R_ref=system.meta["R_op"])
    ok = torch.isfinite(res_n)
    lhs = (y * f).sum(1)
    out = {
        "rd_oracle_bound_radius": Rs,
        "rd_oracle_viol_frac_far":float((res_n[ok] > 1e-6).float().mean()) if ok.any() else 1.0,
        "rd_oracle_viol_mean_far": float(torch.relu(res_n[ok]).mean()) if ok.any() else float("inf"),
        "rd_oracle_inward_frac_far": float((lhs[ok] <= 0).float().mean()) if ok.any() else 0.0,
    }
    return out
