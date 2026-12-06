"""Vector fields of the paper's example systems and the radial profile h(r) = sup_{|y|=r} y^T F(x* + y).

Parameters:
- CHN: the 3-d Hill example of Appendix B (Table B2, table_b2.py): T circulant (1,2,1),
  Gamma = diag(2, 3, 4) (the table's g = 2, which has two stable equilibria), I = 1, phi(x) = x^4 / (x^4 + 1).
- Random network: the training realization of radconf/systems.py (S7): N = 64, g = 1.5, W from
  default_rng(20240117), zero diagonal; F = -x + W tanh x.
- Reduced modern Hopfield (Model B): patterns from default_rng(0), drawn after the 4 x (5, 64) initial-condition
  draws of the random-network example: F = xi_out softmax(xi_in v) - v + I.
- Hopf (S3): linear 0.5, rotation 1, cubic 1. Lorenz (S5): 10, 28, 8/3. Van der Pol (S2): mu = 1.
  Linear spiral (S1) and double well (S4) as in radconf/systems.py.
The supremum is computed by projected gradient ascent on the sphere from many random starts (and the best
random direction is kept if larger), so it is a lower estimate of the true supremum; closed forms are used
where they exist (Hopf, Van der Pol, Lorenz) as checks.
"""
from __future__ import annotations

import numpy as np
import torch

torch.set_default_dtype(torch.float64)

# ---------------------------------------------------------------- parameters
T_CHN = np.array([[1, 2, 1], [1, 1, 2], [2, 1, 1]], float)
G_CHN = np.diag([2.0, 3.0, 4.0])
I_CHN = np.ones(3)

N_RN = 64
W_RN = np.random.default_rng(20240117).standard_normal((N_RN, N_RN)) * (1.5 / np.sqrt(N_RN))
np.fill_diagonal(W_RN, 0.0)

_rng = np.random.default_rng(0)
for _ in range(4):
    _rng.standard_normal((5, 64))            # the Sompolinsky initial conditions drawn first in the check script
XI_OUT = _rng.choice([-1.0, 1.0], size=(10, 6)) * 3.0
XI_IN = _rng.standard_normal((6, 10)) * 2.0
I_MHN = 0.5 * _rng.standard_normal(10)

SIG, RHO, BET = 10.0, 28.0, 8.0 / 3.0
M_SPIRAL = np.array([[-0.15, -1.0], [1.0, -0.15]])


# ---------------------------------------------------------------- fields (torch, batched over rows)
def _t(a):
    return torch.as_tensor(a)


def f_chn(x):
    phi = x ** 4 / (x ** 4 + 1.0)
    return phi @ _t(T_CHN).T - x @ _t(G_CHN).T + _t(I_CHN)


def f_rn(x):
    return -x + torch.tanh(x) @ _t(W_RN).T


def f_mhn(x):
    p = torch.softmax(x @ _t(XI_IN).T, dim=-1)
    return p @ _t(XI_OUT).T - x + _t(I_MHN)


def f_hopf(x):
    r2 = (x ** 2).sum(-1, keepdim=True)
    a, b = x[..., :1], x[..., 1:]
    return torch.cat([0.5 * a - b - r2 * a, a + 0.5 * b - r2 * b], -1)


def f_lorenz(x):
    a, b, c = x[..., 0:1], x[..., 1:2], x[..., 2:3]
    return torch.cat([SIG * (b - a), a * (RHO - c) - b, a * b - BET * c], -1)


def f_vdp(x):
    a, b = x[..., :1], x[..., 1:]
    return torch.cat([b, 1.0 * (1 - a ** 2) * b - a], -1)


def f_spiral(x):
    return x @ _t(M_SPIRAL).T


def f_dwell(x):
    r2 = (x ** 2).sum(-1, keepdim=True)
    a, b = x[..., :1], x[..., 1:]
    return torch.cat([-(r2 - 1) * a + b - 0.1 * a, -(r2 - 1) * b - a - 0.1 * b], -1)


# name: (field, dimension, center, analytic (C, D, E, p, q) or None)
SYSTEMS = {
    "CHN": (f_chn, 3, np.zeros(3), (float(G_CHN.diagonal().min()), np.linalg.norm(T_CHN, 2) * np.sqrt(3) + np.linalg.norm(I_CHN), 0.0, 1.0, 2.0)),
    "S7": (f_rn, 64, np.zeros(64), (1.0, np.sqrt(N_RN) * np.linalg.norm(W_RN, 2), 0.0, 1.0, 2.0)),
    "MHN": (f_mhn, 10, np.zeros(10), (1.0, np.linalg.norm(XI_OUT, axis=0).max() + np.linalg.norm(I_MHN), 0.0, 1.0, 2.0)),
    "S3": (f_hopf, 2, np.zeros(2), (1.0, 0.5, 0.0, 2.0, 4.0)),
    "S5": (f_lorenz, 3, np.array([0.0, 0.0, SIG + RHO]), (min(SIG, 1.0, BET), BET * (SIG + RHO), 0.0, 1.0, 2.0)),
}


def r_star(C, D, E, p, q):
    """Crossover radius of -C r^q + D r^p + E (E = 0 here): (D / C)^(1 / (q - p))."""
    assert E == 0
    return (D / C) ** (1.0 / (q - p))


def sup_sphere(f, n, center, r, k=768, steps=300, lr=0.05, seed=0):
    """Lower estimate of sup_{|u|=1} (r u)^T f(center + r u) by projected gradient ascent from k starts."""
    g = torch.Generator().manual_seed(seed)
    c = _t(center)
    v = torch.randn(k, n, generator=g)
    with torch.no_grad():
        u0 = v / v.norm(dim=1, keepdim=True)
        best_random = float(((r * u0) * f(c + r * u0)).sum(1).max())
    v.requires_grad_(True)
    opt = torch.optim.Adam([v], lr=lr)
    for _ in range(steps):
        u = v / v.norm(dim=1, keepdim=True)
        val = ((r * u) * f(c + r * u)).sum(1)
        opt.zero_grad()
        (-val.sum()).backward()
        opt.step()
    with torch.no_grad():
        u = v / v.norm(dim=1, keepdim=True)
        best = float(((r * u) * f(c + r * u)).sum(1).max())
    return max(best, best_random)


def profile(name, radii, **kw):
    f, n, c, _ = SYSTEMS[name] if name in SYSTEMS else EXTRA[name]
    return np.array([sup_sphere(f, n, c, r, **kw) for r in radii])


EXTRA = {
    "S5_origin": (f_lorenz, 3, np.zeros(3), None),
    "S2": (f_vdp, 2, np.zeros(2), None),
    "S1": (f_spiral, 2, np.zeros(2), None),
    "S4": (f_dwell, 2, np.zeros(2), None),
}


def simulate(f, x0, t_end, dt):
    """Classical RK4 of the torch field (rows of x0), returns array [steps + 1, batch, n]."""
    x = _t(np.atleast_2d(x0)).clone()
    out = [x.numpy().copy()]
    with torch.no_grad():
        for _ in range(int(round(t_end / dt))):
            k1 = f(x); k2 = f(x + 0.5 * dt * k1); k3 = f(x + 0.5 * dt * k2); k4 = f(x + dt * k3)
            x = x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
            out.append(x.numpy().copy())
    return np.array(out)
