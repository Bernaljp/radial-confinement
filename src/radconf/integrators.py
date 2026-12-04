"""ODE integration: torchdiffeq wrapper with a fixed-step RK4 fallback.

An optional NFE counter records the number of vector-field evaluations.
"""
from __future__ import annotations
from typing import Callable, Optional

import torch

try:
    from torchdiffeq import odeint as _odeint, odeint_adjoint as _odeint_adjoint
    HAS_TORCHDIFFEQ = True
except Exception:  # pragma: no cover
    HAS_TORCHDIFFEQ = False


class _Counter:
    def __init__(self):
        self.n = 0


def _wrap(model: Callable[[torch.Tensor], torch.Tensor], counter: Optional[_Counter]):
    def func(t, y):
        if counter is not None:
            counter.n += 1
        return model(y)
    return func


def rk4_fixed(func, y0: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    ys = [y0]
    y = y0
    for i in range(len(t) - 1):
        dt = (t[i + 1] - t[i])
        k1 = func(t[i], y)
        k2 = func(t[i] + dt / 2, y + dt / 2 * k1)
        k3 = func(t[i] + dt / 2, y + dt / 2 * k2)
        k4 = func(t[i] + dt, y + dt * k3)
        y = y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        ys.append(y)
    return torch.stack(ys, 0)


def integrate(model, y0: torch.Tensor, t: torch.Tensor,
              method: str = "dopri5", rtol: float = 1e-6, atol: float = 1e-8,
              adjoint: bool = False, use_torchdiffeq: bool = True,
              count_nfe: bool = False):
    """Integrate dy/dt = model(y) on grid t. Returns (traj [T, ...], nfe or None).

    traj[0] == y0. Adjoint is incompatible with double-backprop fields (Level 3c),
    so callers pass adjoint=False for those.
    """
    counter = _Counter() if count_nfe else None
    func = _wrap(model, counter)
    if use_torchdiffeq and HAS_TORCHDIFFEQ:
        od = _odeint_adjoint if adjoint else _odeint
        traj = od(func, y0, t, method=method, rtol=rtol, atol=atol)
    else:
        traj = rk4_fixed(func, y0, t)
    return traj, (counter.n if counter is not None else None)
