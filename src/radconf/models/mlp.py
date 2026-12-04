"""Neural-net building blocks.

- MLP: plain multilayer perceptron.
- SpectralNormMLP: Lipschitz-capped MLP (Lip <= target_lip) via per-layer spectral
  normalization and 1-Lipschitz activations, output scaled by target_lip.
- SmoothScalarNet: scalar potential with a *certified* bound Lip(grad psi) <= ell,
  via a single softplus hidden layer with ||W|| <= 1 and ||v||_inf <= ell / 0.25.
- MatrixField: state-dependent matrix B(x); used antisymmetrized so x^T (B - B^T) x = 0.
- ICNN: input-convex neural network for the learned Lyapunov function (Level 4).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm
import torch.nn.utils.parametrize  # noqa: F401  (ExactSpectralNorm)

_ACT = {"tanh": nn.Tanh, "relu": nn.ReLU, "softplus": nn.Softplus, "gelu": nn.GELU}


class MLP(nn.Module):
    def __init__(self, n_in: int, n_out: int, hidden: int = 64, depth: int = 2,
                 activation: str = "tanh"):
        super().__init__()
        act = _ACT[activation]
        dims = [n_in] + [hidden] * depth + [n_out]
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(act())
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class ExactSpectralNorm(nn.Module):
    """Parametrization W -> W / ||W||_2 with the exact largest singular value (SVD).

    torch's spectral_norm estimates ||W||_2 by power iteration, which approaches it from below, so a normalized
    layer can end up with spectral norm slightly above 1 and a Lipschitz bound built on it can fail. Here the
    normalized matrix has spectral norm 1 up to rounding. The value is recomputed at every call while training
    (exact gradients) and cached in eval mode without gradients until the weight changes.
    """

    def __init__(self):
        super().__init__()
        self._cache = None

    def forward(self, W):
        if not self.training and not torch.is_grad_enabled():
            if self._cache is None or self._cache[0] != W._version:
                self._cache = (W._version, torch.linalg.matrix_norm(W, ord=2))
            return W / self._cache[1]
        return W / torch.linalg.matrix_norm(W, ord=2)


class SpectralNormMLP(nn.Module):
    """MLP with Lipschitz constant <= target_lip.

    Each linear layer is spectral-normalized (spectral norm <= 1); activations are
    1-Lipschitz (relu/tanh); the composition is 1-Lipschitz and the output is scaled
    by target_lip.
    """

    def __init__(self, n_in: int, n_out: int, hidden: int = 64, depth: int = 2,
                 activation: str = "relu", target_lip: float = 0.9, n_power: int = 5, exact: bool = False):
        super().__init__()
        self.n = n_in
        self.n_out = n_out
        self.target_lip = float(target_lip)
        act = _ACT[activation]
        dims = [n_in] + [hidden] * depth + [n_out]
        layers = []
        for i in range(len(dims) - 1):
            if exact:       # exact normalization (SVD): the Lipschitz bound holds exactly
                lin = nn.Linear(dims[i], dims[i + 1])
                torch.nn.utils.parametrize.register_parametrization(lin, "weight", ExactSpectralNorm())
            else:           # power-iteration estimate (torch default)
                lin = spectral_norm(nn.Linear(dims[i], dims[i + 1]), n_power_iterations=n_power)
            layers.append(lin)
            if i < len(dims) - 2:
                layers.append(act())
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.target_lip * self.net(x)

    def lipschitz(self) -> float:
        return self.target_lip


class SmoothScalarNet(nn.Module):
    """Scalar potential psi(x) with a certified bound Lip(grad psi) <= ell.

    psi(x) = v^T softplus(W x + b), with ||W|| <= 1 (spectral norm) and
    |v_j| <= ell / M where M = sup softplus'' = 0.25. Then the Hessian satisfies
    ||H|| <= ||W||^2 * M * ||v||_inf <= ell.
    """

    _M = 0.25  # sup of softplus'' = sup sigmoid' = 1/4

    def __init__(self, n_in: int, hidden: int = 128, ell: float = 0.9):
        super().__init__()
        self.lin = spectral_norm(nn.Linear(n_in, hidden), n_power_iterations=5)
        self.v_raw = nn.Parameter(0.01 * torch.randn(hidden))
        self.ell = float(ell)

    def v(self):
        # bound ||v||_inf <= ell / M
        return (self.ell / self._M) * torch.tanh(self.v_raw)

    def forward(self, x):
        h = F.softplus(self.lin(x))  # [B, hidden]
        return h @ self.v()          # [B]

    def lip_grad(self) -> float:
        return self.ell


class MatrixField(nn.Module):
    """x -> B(x) in R^{n x n}. Antisymmetrized elsewhere so x^T (B - B^T) x = 0."""

    def __init__(self, n: int, hidden: int = 64, depth: int = 2, activation: str = "tanh",
                 scale: float = 1.0):
        super().__init__()
        self.n = n
        self.scale = scale
        self.net = MLP(n, n * n, hidden=hidden, depth=depth, activation=activation)

    def forward(self, x):
        B = self.net(x).view(-1, self.n, self.n)
        return self.scale * B


class ICNN(nn.Module):
    """Input-convex neural network (Amos, Xu, Kolter 2017): convex in x.

    Nonnegativity of z->z weights and the readout is enforced via softplus.
    """

    def __init__(self, n_in: int, hidden: int = 64, depth: int = 2):
        super().__init__()
        self.Wx = nn.ModuleList([nn.Linear(n_in, hidden) for _ in range(depth)])
        self.Wz = nn.ModuleList([nn.Linear(hidden, hidden, bias=False) for _ in range(depth - 1)])
        self.readout = nn.Linear(hidden, 1)

    def forward(self, x):
        z = F.softplus(self.Wx[0](x))
        for i in range(len(self.Wz)):
            zz = F.linear(z, F.softplus(self.Wz[i].weight))
            z = F.softplus(self.Wx[i + 1](x) + zz)
        out = F.linear(z, F.softplus(self.readout.weight), self.readout.bias)
        return out.squeeze(-1)  # [B]
