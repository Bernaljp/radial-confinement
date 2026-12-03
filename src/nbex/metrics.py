"""Evaluation metrics and plotting artifacts for a trained field model.

compute_all_metrics returns (metrics_dict, artifacts_dict). The metrics dict is JSON
scalars; the artifacts dict holds numpy arrays saved to rollouts.npz for figures.
"""
from __future__ import annotations
from typing import Dict, Tuple

import numpy as np
import torch

from .integrators import integrate
from .losses import sample_shell
from .systems import System, integrate_truth, _f_batch

BLOWUP = 1e4  # ||x|| above this (or non-finite) counts as divergence


class _Driven:
    """Wrap a trained model with a constant additive input u for the ISS test."""

    def __init__(self, model, u):
        self.model = model
        self.u = u
        self.grad_in_forward = model.grad_in_forward

    def __call__(self, x):
        return self.model(x) + self.u


# ----------------------------- helpers -----------------------------

def _t(x, device):
    return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)


@torch.no_grad()
def rollout(model, x0_np: np.ndarray, t_np: np.ndarray, device) -> Tuple[np.ndarray, np.ndarray]:
    """Fixed-step RK4 rollout (safe against divergent fields). Returns (traj [B,T,n], finite[B])."""
    x0 = _t(x0_np, device)
    t = _t(t_np, device)
    traj, _ = integrate(model, x0, t, method="rk4", use_torchdiffeq=True)
    traj = traj.transpose(0, 1)  # [B, T, n]
    arr = traj.detach().cpu().numpy()
    finite = np.isfinite(arr).all(axis=(1, 2))
    return arr, finite


def nrmse(pred: np.ndarray, true: np.ndarray) -> float:
    """Normalized RMSE over all entries; robust to non-finite pred (returns large).

    Trajectories whose reference is not finite are left out: the fixed-step reference solver can blow up from a
    stiff start (Van der Pol near the outer edge of its far shell, 3 of 250 distant starts, all in seed 4). Every
    earlier campaign had finite references, so its values are unchanged."""
    if true.ndim == 3:
        ok = np.isfinite(true).all(axis=(1, 2))
        if not ok.all():
            pred, true = pred[ok], true[ok]
    mask = np.isfinite(pred).all(axis=-1)
    if mask.sum() == 0:
        return float("inf")
    diff = pred[mask] - true[mask]
    rms_true = np.sqrt(np.mean(true[mask] ** 2)) + 1e-8
    return float(np.sqrt(np.mean(diff ** 2)) / rms_true)


def _field(model, x_np, device):
    x = _t(x_np, device)
    if model.grad_in_forward:
        fx = model(x)
    else:
        with torch.no_grad():
            fx = model(x)
    return fx.detach().cpu().numpy()


# ----------------------------- main -----------------------------

def compute_all_metrics(model, flags, system: System, data: dict, cfg: dict, device) -> Tuple[Dict, Dict]:
    model.eval()
    m: Dict = {}
    art: Dict = {}
    n = system.n
    meta = system.meta
    dt = meta["dt"]
    t_train = data["t_train"]
    rng = np.random.default_rng(12345)

    # ---- interpolation error (in-distribution ICs, training horizon) ----
    pred_in, _ = rollout(model, data["interp_test"]["x0"], t_train, device)
    m["interp_nrmse"] = nrmse(pred_in, data["interp_test"]["X"])

    # ---- extrapolation in space (far ICs, training horizon) ----
    pred_ex, _ = rollout(model, data["extrap_test"]["x0"], t_train, device)
    m["extrap_space_nrmse"] = nrmse(pred_ex, data["extrap_test"]["X"])

    # ---- extrapolation in time (interp ICs, extended horizon) ----
    T_ext = meta["T_ext"]
    t_ext = np.arange(0, T_ext + 1e-9, dt)
    x0_ov = data["interp_test"]["x0"][: min(30, len(data["interp_test"]["x0"]))]
    true_ext = integrate_truth(system, x0_ov, t_ext)
    pred_ext, _ = rollout(model, x0_ov, t_ext, device)
    m["extrap_time_nrmse"] = nrmse(pred_ext, true_ext)

    # valid prediction time: first t where per-step nrmse exceeds 0.3
    idx_train = len(t_train)
    err_t = _err_vs_time(pred_ext, true_ext)  # [T]
    thr = 0.3
    over = np.where(err_t > thr)[0]
    m["valid_pred_time"] = float(t_ext[over[0]]) if len(over) else float(T_ext)

    art["t_ext"] = t_ext
    art["err_vs_time"] = err_t
    art["t_train_end"] = float(t_train[-1])
    art["traj_true_ov"] = true_ext[: min(6, len(x0_ov))]
    art["traj_pred_ov"] = pred_ext[: min(6, len(x0_ov))]

    # ---- field errors ----
    x_in = system.sample_ic("interp", 400, rng)
    m["field_err_interp"] = _field_err(model, system, x_in, device)
    x_far = sample_shell(400, n, meta["R_far_lo"], meta["R_far_hi"]).numpy()
    m["field_err_far"] = _field_err(model, system, x_far, device)

    # ---- radial field diagnostics ----
    radii = np.linspace(0.2, meta["R_far_hi"] * 1.2, 25)
    r_model, r_true = [], []
    for R in radii:
        u = rng.standard_normal((64, n)); u /= np.linalg.norm(u, axis=1, keepdims=True) + 1e-12
        xs = u * R
        fm = _field(model, xs, device)
        ft = _f_batch(system, xs)
        r_model.append(np.mean(np.sum(xs * fm, axis=1)))
        r_true.append(np.mean(np.sum(xs * ft, axis=1)))
    art["radial_radii"] = radii
    art["radial_r_model"] = np.array(r_model)
    art["radial_r_true"] = np.array(r_true)
    # sign-negative fraction on far shell
    ff = _field(model, x_far, device)
    r_far = np.sum(x_far * ff, axis=1)
    m["radial_neg_frac_far"] = float(np.mean(r_far <= 0))
    m["radial_mean_far"] = float(np.mean(r_far[np.isfinite(r_far)])) if np.isfinite(r_far).any() else float("inf")

    # ---- boundedness / divergence (long rollout from far + interp ICs) ----
    T_long = meta["T_long"]
    t_long = np.arange(0, T_long + 1e-9, dt * 2)
    x0_far = np.concatenate([
        system.sample_ic("extrap", 24, rng),
        system.sample_ic("interp", 12, rng),
    ], axis=0)
    long_traj, finite = rollout(model, x0_far, t_long, device)
    norms = np.linalg.norm(long_traj, axis=2)  # [B, T]
    sup = np.nanmax(np.where(np.isfinite(norms), norms, np.nan), axis=1)
    diverged = (~finite) | (sup > BLOWUP)
    m["divergence_prob"] = float(np.mean(diverged))
    good = ~diverged
    tail = norms[:, int(0.8 * len(t_long)):]
    meas_radius = float(np.nanmax(tail[good])) if good.any() else float("inf")
    m["measured_radius"] = meas_radius
    m["sup_norm_median"] = float(np.nanmedian(sup[good])) if good.any() else float("inf")

    cert = model.absorbing_radius() if flags.get("certified") else None
    m["certified_radius"] = float(cert) if cert is not None else None
    if cert is not None and np.isfinite(meas_radius):
        m["radius_ratio"] = float(meas_radius / cert)
    else:
        m["radius_ratio"] = None

    # save a few long-norm traces for the money-shot figure
    keep = min(10, long_traj.shape[0])
    art["long_t"] = t_long
    art["long_norm"] = np.where(np.isfinite(norms[:keep]), norms[:keep], BLOWUP)

    # ---- ISS: absorbing radius vs constant input magnitude (2D non-chaotic) ----
    if n == 2 and meta.get("attractor") != "chaos":
        u_mags = [0.0, 0.5, 1.0, 2.0]
        iss_r = []
        x0i = system.sample_ic("interp", 8, rng)
        t_i = np.arange(0, meta["T_long"] + 1e-9, dt * 2)
        for um in u_mags:
            driven = _Driven(model, _t(np.array([um, 0.0]), device))
            tr, _fin = rollout(driven, x0i, t_i, device)
            nn_ = np.linalg.norm(tr, axis=2)
            tr_tail = nn_[:, int(0.7 * len(t_i)):]
            vals = tr_tail[np.isfinite(tr_tail)]
            iss_r.append(float(vals.max()) if vals.size else float("inf"))
        art["iss_u"] = np.array(u_mags)
        art["iss_radius"] = np.array(iss_r)
        m["iss_radius_at_u2"] = iss_r[-1] if np.isfinite(iss_r[-1]) else None

    # ---- phase-portrait grid (2D only) ----
    if n == 2:
        g = np.linspace(-meta["R_far_hi"], meta["R_far_hi"], 21)
        gx, gy = np.meshgrid(g, g)
        pts = np.stack([gx.ravel(), gy.ravel()], axis=1)
        fm = _field(model, pts, device)
        ft = np.stack([system.f_np(0, p) for p in pts])
        art["grid"] = g
        art["f_model_grid"] = fm.reshape(21, 21, 2)
        art["f_true_grid"] = ft.reshape(21, 21, 2)

    # ---- attractor / qualitative metrics by type ----
    _attractor_metrics(model, system, device, m, art, rng)

    # ---- compute cost ----
    m["n_params"] = int(sum(p.numel() for p in model.parameters()))
    m["certified"] = bool(flags.get("certified"))
    m["grad_in_forward"] = bool(flags.get("grad_in_forward"))
    return m, art


def _err_vs_time(pred, true):
    T = pred.shape[1]
    out = np.empty(T)
    for k in range(T):
        out[k] = nrmse(pred[:, k:k + 1, :], true[:, k:k + 1, :])
    return out


def _field_err(model, system, x_np, device):
    fm = _field(model, x_np, device)
    ft = _f_batch(system, x_np)
    d = fm - ft
    mask = np.isfinite(d).all(axis=1)
    if mask.sum() == 0:
        return float("inf")
    return float(np.sqrt(np.mean(np.sum(d[mask] ** 2, axis=1))))


def _attractor_metrics(model, system, device, m, art, rng):
    typ = system.meta.get("attractor")
    n = system.n
    dt = system.meta["dt"]
    if typ == "point":
        # learned equilibrium: long rollout from small IC, endpoint; and Jacobian eigenvalues at 0
        x0 = 0.5 * rng.standard_normal((8, n))
        t = np.arange(0, system.meta["T_long"] + 1e-9, dt * 2)
        tr, fin = rollout(model, x0, t, device)
        end = tr[fin, -1] if fin.any() else tr[:, -1]
        m["fixed_point_error"] = float(np.mean(np.linalg.norm(end, axis=1)))
        m["jac_eig_real_max"] = _jac_eig_real_max(model, np.zeros((1, n)), device)
    elif typ in ("cycle", "ring"):
        t = np.arange(0, system.meta["T_long"] + 1e-9, dt)
        x0 = system.sample_ic("interp", 8, rng)
        tr, fin = rollout(model, x0, t, device)
        tail = tr[:, int(0.6 * len(t)):]
        r = np.linalg.norm(tail, axis=2)
        m["cycle_amplitude"] = float(np.nanmean(r[np.isfinite(r)])) if np.isfinite(r).any() else float("inf")
        if system.meta.get("attractor") == "cycle" and n == 2 and np.isfinite(tr).all():
            m["cycle_period"] = _estimate_period(tail[0], dt)
        art["tail_radii"] = r.ravel()[np.isfinite(r.ravel())]
        if "cycle_radius" in system.meta:
            m["cycle_radius_true"] = system.meta["cycle_radius"]
        if "ring_radius" in system.meta:
            m["ring_radius_true"] = system.meta["ring_radius"]
    elif typ == "chaos":
        # Lorenz statistics: per-coord Wasserstein between model and true long rollouts
        from scipy.stats import wasserstein_distance
        t = np.arange(0, system.meta["T_long"] + 1e-9, dt)
        x0 = system.sample_ic("interp", 1, rng)
        tr, fin = rollout(model, x0, t, device)
        true = integrate_truth(system, x0, t)
        transient = int(0.3 * len(t))
        # number of steps within the max training horizon T_train, for two-colour plots
        train_steps = int(min(system.meta["T_train"], system.meta["T_long"]) / dt)
        if fin.all() and np.isfinite(tr).all():
            wd = [float(wasserstein_distance(tr[0, transient:, k], true[0, transient:, k]))
                  for k in range(n)]
            m["lorenz_wasserstein_mean"] = float(np.mean(wd))
            m["lorenz_wasserstein_per_coord"] = wd
            # store the FULL rollouts from t=0 (plotting colours [0:train_steps] separately);
            # statistics above still use the post-transient slice only.
            art["lorenz_true"] = true[0]
            art["lorenz_pred"] = tr[0]
            art["lorenz_train_steps"] = np.array(int(train_steps))
        else:
            m["lorenz_wasserstein_mean"] = float("inf")


def _jac_eig_real_max(model, x_np, device):
    x = _t(x_np, device).requires_grad_(True)
    with torch.enable_grad():
        fx = model(x)[0]
        J = torch.stack([torch.autograd.grad(fx[i], x, retain_graph=True, create_graph=False)[0][0]
                         for i in range(fx.shape[0])])
    ev = np.linalg.eigvals(J.detach().cpu().numpy())
    return float(np.max(ev.real))


def _estimate_period(traj, dt):
    # zero-crossings of the (centered) first coordinate
    x = traj[:, 0] - np.mean(traj[:, 0])
    sign = np.sign(x)
    cross = np.where((sign[:-1] < 0) & (sign[1:] >= 0))[0]
    if len(cross) < 2:
        return float("nan")
    periods = np.diff(cross) * dt
    return float(np.median(periods))
