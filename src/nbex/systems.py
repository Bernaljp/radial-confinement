"""Ground-truth dynamical systems and trajectory data generation.

Each system exposes a physical field in both numpy (for scipy.solve_ivp ground truth)
and torch (for radial-field / field-error metrics) form, plus metadata (operating and
far-field radii, horizons) and an initial-condition sampler for interpolation vs
extrapolation-in-space.

Systems: S1 linear spiral, S2 Van der Pol, S3 Hopf, S4 double-well+rotation, S5 Lorenz.
S6 is a training *protocol* (restricted inner-disk training) applied to a base 2D system.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Callable, Dict, Optional
import os
import tempfile

import numpy as np


def _cache_dir():
    d = os.path.join(tempfile.gettempdir(), "nbex_cache")
    os.makedirs(d, exist_ok=True)
    return d


def _f_batch(system, X):
    """Batched ground-truth field via the system's torch field (float64)."""
    import torch
    with torch.no_grad():
        return system.f_torch(torch.as_tensor(X, dtype=torch.float64)).cpu().numpy()


# ----------------------------- physical vector fields -----------------------------

def f_linear_np(t, x):
    M = np.array([[-0.15, -1.0], [1.0, -0.15]])
    return M @ x


def f_linear_torch(x):
    import torch
    M = torch.tensor([[-0.15, -1.0], [1.0, -0.15]], dtype=x.dtype, device=x.device)
    return x @ M.T


def f_vdp_np(t, x, mu=1.0):
    return np.array([x[1], mu * (1 - x[0] ** 2) * x[1] - x[0]])


def f_vdp_torch(x, mu=1.0):
    import torch
    return torch.stack([x[:, 1], mu * (1 - x[:, 0] ** 2) * x[:, 1] - x[:, 0]], dim=1)


def f_hopf_np(t, x, lam=0.5, w=1.0, mu=1.0):
    r2 = x[0] ** 2 + x[1] ** 2
    return np.array([lam * x[0] - w * x[1] - mu * r2 * x[0],
                     w * x[0] + lam * x[1] - mu * r2 * x[1]])


def f_hopf_torch(x, lam=0.5, w=1.0, mu=1.0):
    import torch
    r2 = (x ** 2).sum(1)
    return torch.stack([lam * x[:, 0] - w * x[:, 1] - mu * r2 * x[:, 0],
                        w * x[:, 0] + lam * x[:, 1] - mu * r2 * x[:, 1]], dim=1)


def f_dwr_np(t, x, w=1.0, leak=0.1):
    r2 = x[0] ** 2 + x[1] ** 2
    return np.array([-(r2 - 1) * x[0] + w * x[1] - leak * x[0],
                     -(r2 - 1) * x[1] - w * x[0] - leak * x[1]])


def f_dwr_torch(x, w=1.0, leak=0.1):
    import torch
    r2 = (x ** 2).sum(1)
    return torch.stack([-(r2 - 1) * x[:, 0] + w * x[:, 1] - leak * x[:, 0],
                        -(r2 - 1) * x[:, 1] - w * x[:, 0] - leak * x[:, 1]], dim=1)


def f_lorenz_np(t, x, sigma=10.0, rho=28.0, beta=8.0 / 3.0):
    return np.array([sigma * (x[1] - x[0]),
                     x[0] * (rho - x[2]) - x[1],
                     x[0] * x[1] - beta * x[2]])


def f_lorenz_torch(x, sigma=10.0, rho=28.0, beta=8.0 / 3.0):
    import torch
    return torch.stack([sigma * (x[:, 1] - x[:, 0]),
                        x[:, 0] * (rho - x[:, 2]) - x[:, 1],
                        x[:, 0] * x[:, 1] - beta * x[:, 2]], dim=1)


# Sompolinsky-type random recurrent network (Sompolinsky, Crisanti and Sommers 1988):
#   f(h) = -gamma h + tanh(h) @ W^T ,  W ~ N(0, g^2/N), zero diagonal, g>1 -> chaos.
# The coupling matrix is fixed at import so the ground truth is deterministic.
_SOMP_N = 64
_SOMP_G = 1.5
_SOMP_GAMMA = 1.0


def _somp_W():
    rng = np.random.default_rng(20240117)
    W = rng.standard_normal((_SOMP_N, _SOMP_N)) * (_SOMP_G / np.sqrt(_SOMP_N))
    np.fill_diagonal(W, 0.0)
    return W.astype(np.float64)


_SOMP_W = _somp_W()
_SOMP_SEED_IC = (0.5 * np.random.default_rng(11).standard_normal(_SOMP_N)).tolist()


def f_somp_np(t, x):
    return -_SOMP_GAMMA * x + np.tanh(x) @ _SOMP_W.T


def f_somp_torch(x):
    import torch
    W = torch.as_tensor(_SOMP_W, dtype=x.dtype, device=x.device)
    return -_SOMP_GAMMA * x + torch.tanh(x) @ W.T


# ----------------------------- system container -----------------------------

@dataclass
class System:
    name: str
    n: int
    f_np: Callable
    f_torch: Callable
    meta: Dict
    _attractor_cache: Optional[np.ndarray] = field(default=None, repr=False)

    # -- initial condition samplers --
    def sample_ic(self, kind: str, N: int, rng: np.random.Generator) -> np.ndarray:
        if kind == "interp":
            if self.meta.get("attractor") == "chaos":
                return self._attractor_points(N, rng)
            return _ball(N, self.n, self.meta["R_op"], rng)
        elif kind == "extrap":
            return _shell(N, self.n, self.meta["R_far_lo"], self.meta["R_far_hi"], rng)
        else:
            raise ValueError(kind)

    def _attractor_points(self, N: int, rng: np.random.Generator) -> np.ndarray:
        if self._attractor_cache is None:
            cpath = os.path.join(_cache_dir(), f"attractor_{self.name.replace(':', '_')}.npy")
            if os.path.exists(cpath):
                self._attractor_cache = np.load(cpath)
            else:
                x0 = np.array(self.meta.get("seed_ic", [1.0, 1.0, 1.0]))[: self.n][None, :]
                T = self.meta.get("attractor_T", 150.0)
                dt = self.meta.get("dt", 0.01)
                t = np.arange(0, T, dt)
                traj = integrate_truth(self, x0, t)[0]  # [T, n]
                transient = int(len(traj) * 0.2)
                self._attractor_cache = traj[transient:]
                try:
                    np.save(cpath, self._attractor_cache)
                except Exception:
                    pass
        pool = self._attractor_cache
        idx = rng.integers(0, len(pool), size=N)
        return pool[idx] + 0.01 * rng.standard_normal((N, self.n))


def _ball(N, n, R, rng):
    u = rng.standard_normal((N, n))
    u /= np.linalg.norm(u, axis=1, keepdims=True) + 1e-12
    r = R * rng.random((N, 1)) ** (1.0 / n)
    return u * r


def _shell(N, n, lo, hi, rng):
    u = rng.standard_normal((N, n))
    u /= np.linalg.norm(u, axis=1, keepdims=True) + 1e-12
    r = lo + (hi - lo) * rng.random((N, 1))
    return u * r


# ----------------------------- registry -----------------------------

def _make_systems() -> Dict[str, System]:
    S = {}
    S["S1"] = System("S1", 2, f_linear_np, f_linear_torch, dict(
        title="Stable linear spiral", difficulty="easy", attractor="point",
        R_op=2.0, R_far_lo=3.0, R_far_hi=6.0, T_train=10.0, dt=0.05,
        T_ext=30.0, T_long=60.0))
    S["S2"] = System("S2", 2, f_vdp_np, f_vdp_torch, dict(
        title="Van der Pol", difficulty="moderate", attractor="cycle",
        R_op=3.0, R_far_lo=4.0, R_far_hi=8.0, T_train=20.0, dt=0.05,
        T_ext=60.0, T_long=120.0, ref_substeps_extrap=100))
    S["S3"] = System("S3", 2, f_hopf_np, f_hopf_torch, dict(
        title="Supercritical Hopf", difficulty="moderate", attractor="cycle",
        cycle_radius=float(np.sqrt(0.5)), cycle_period=float(2 * np.pi / 1.0),
        R_op=1.4, R_far_lo=2.0, R_far_hi=6.0, T_train=15.0, dt=0.05,
        T_ext=45.0, T_long=90.0, ref_substeps_extrap=100))
    S["S4"] = System("S4", 2, f_dwr_np, f_dwr_torch, dict(
        title="Double-well + rotation", difficulty="hard", attractor="ring",
        ring_radius=1.0, R_op=1.8, R_far_lo=2.5, R_far_hi=6.0, T_train=15.0, dt=0.05,
        T_ext=45.0, T_long=90.0, ref_substeps_extrap=100))
    S["S5"] = System("S5", 3, f_lorenz_np, f_lorenz_torch, dict(
        title="Lorenz", difficulty="hard", attractor="chaos",
        seed_ic=[1.0, 1.0, 1.0], attractor_T=200.0,
        R_op=30.0, R_far_lo=45.0, R_far_hi=80.0, T_train=3.0, dt=0.01,
        T_ext=9.0, T_long=40.0, ref_substeps_extrap=100))
    S["S7"] = System("S7", _SOMP_N, f_somp_np, f_somp_torch, dict(
        title="Sompolinsky RNN (64D)", difficulty="hard", attractor="chaos",
        seed_ic=_SOMP_SEED_IC, attractor_T=120.0,
        R_op=8.0, R_far_lo=14.0, R_far_hi=28.0, T_train=6.0, dt=0.05,
        T_ext=18.0, T_long=30.0))
    return S


SYSTEMS = _make_systems()


def get_system(name: str) -> System:
    # base systems, or the S6 protocol "S6:<base>"
    if name.startswith("S6"):
        base = name.split(":")[1] if ":" in name else "S4"
        sys = SYSTEMS[base]
        meta = dict(sys.meta)
        meta["title"] = f"Divergence protocol ({base})"
        meta["protocol"] = "restricted_inner"
        meta["R_op"] = min(1.2, meta["R_op"])          # restricted training region
        meta["T_train"] = min(6.0, meta["T_train"])     # short horizon
        return System(name, sys.n, sys.f_np, sys.f_torch, meta)
    return SYSTEMS[name]


# ----------------------------- data generation -----------------------------

def integrate_truth(system, X0, t, substeps=1):
    """Vectorized fixed-step RK4 ground truth. X0 [N,n], t [T] -> [N,T,n].

    substeps > 1 takes that many classical RK4 steps per sampling interval (used for the distant-start references
    of stiff systems, meta["ref_substeps_extrap"]); substeps = 1 is the original one step per interval."""
    X0 = np.asarray(X0, dtype=np.float64)
    if X0.ndim == 1:
        X0 = X0[None, :]
    N, n = X0.shape
    T = len(t)
    out = np.empty((N, T, n))
    out[:, 0] = X0
    y = X0.copy()
    for i in range(T - 1):
        dt = float(t[i + 1] - t[i])
        if substeps > 1:
            dt = dt / substeps
        for _ in range(substeps):
            k1 = _f_batch(system, y)
            k2 = _f_batch(system, y + 0.5 * dt * k1)
            k3 = _f_batch(system, y + 0.5 * dt * k2)
            k4 = _f_batch(system, y + dt * k3)
            y = y + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        out[:, i + 1] = y
    return out


def generate_data(system: System, cfg: dict, seed: int = 0) -> dict:
    """Build train/val/interp-test/extrap-test trajectory sets."""
    rng = np.random.default_rng(1000 + seed)
    meta = system.meta
    dt = meta["dt"]
    T_train = meta["T_train"]
    t_train = np.arange(0, T_train + 1e-9, dt)

    n_train = cfg.get("n_train", 200)
    n_val = cfg.get("n_val", 50)
    n_interp = cfg.get("n_interp", 50)
    n_extrap = cfg.get("n_extrap", 50)

    # distant-start references with RK4 substeps where one step per sample is too coarse at the outer starts:
    # Hopf and double well (radial rates near -3 r^2, beyond RK4's stability limit), Van der Pol
    # (about 1%; 3 of 250 references blew up) and Lorenz (step error amplified by chaos); the cache name says so
    sub_ex = int(meta.get("ref_substeps_extrap", 1))
    key = (f"data_{system.name.replace(':', '_')}_seed{seed}"
           f"_{n_train}_{n_val}_{n_interp}_{n_extrap}" + (f"_exsub{sub_ex}" if sub_ex > 1 else "") + ".npz")
    path = os.path.join(_cache_dir(), key)
    if os.path.exists(path):
        try:
            z = np.load(path)
            return {
                "name": system.name, "n": system.n, "dt": dt, "t_train": z["t_train"],
                "train": {"x0": z["tr_x0"], "X": z["tr_X"]},
                "val": {"x0": z["va_x0"], "X": z["va_X"]},
                "interp_test": {"x0": z["in_x0"], "X": z["in_X"]},
                "extrap_test": {"x0": z["ex_x0"], "X": z["ex_X"]},
            }
        except Exception:
            pass

    X0_tr = system.sample_ic("interp", n_train, rng)
    X0_va = system.sample_ic("interp", n_val, rng)
    X0_in = system.sample_ic("interp", n_interp, rng)
    X0_ex = system.sample_ic("extrap", n_extrap, rng)
    tr_X = integrate_truth(system, X0_tr, t_train)
    va_X = integrate_truth(system, X0_va, t_train)
    in_X = integrate_truth(system, X0_in, t_train)
    ex_X = integrate_truth(system, X0_ex, t_train, substeps=sub_ex)
    try:
        tmp = path + f".{os.getpid()}.tmp"
        np.savez(tmp, t_train=t_train, tr_x0=X0_tr, tr_X=tr_X, va_x0=X0_va, va_X=va_X,
                 in_x0=X0_in, in_X=in_X, ex_x0=X0_ex, ex_X=ex_X)
        os.replace(tmp, path)
    except Exception:
        pass
    return {
        "name": system.name, "n": system.n, "dt": dt, "t_train": t_train,
        "train": {"x0": X0_tr, "X": tr_X},
        "val": {"x0": X0_va, "X": va_X},
        "interp_test": {"x0": X0_in, "X": in_X},
        "extrap_test": {"x0": X0_ex, "X": ex_X},
    }
