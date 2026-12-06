"""Diagnostics of the 120 retrained Lorenz models (60 vanilla, 60 RD data-derived) for Fig. 2.

Reads RADCONF_FIGURES/fig2/models/<run>.pt (written by capture_models.py) and writes RADCONF_FIGURES/fig2/diag/<run>.npz with
  long rollouts   the 36 starts of the campaign's divergence test (24 distant + 12 on the attractor), integrated with
                  the campaign's integrator (torchdiffeq fixed-grid RK4, float32, grid step 2 dt = 0.02) to T = 200
                  instead of 40; the first 40 time units reproduce the stored long_norm traces.
                  Saved: per-start peak norm, time of the peak, norm at t = 40 and t = 200, first crossing time of
                  1e4, and the norm traces on a coarse grid (every 0.1) plus full resolution up to t = 8.
  radial diag.    on spheres about the origin and about the training centroid c0, radii on a linear grid (0.5..100)
                  and a log grid (1..1e5), 4096 near-uniform (Fibonacci) directions, the same at every radius:
                  mean of (x-c).f / r^2, fraction of the sphere with (x-c).f > 0, max of (x-c).f / r^2,
                  RMS field error ||f_model - f_true|| / RMS ||f_true||, and the mean cosine between the fields.
Usage: python reproducibility/figures/analyze_models.py [n_procs]
"""
import glob
import os
import sys
from multiprocessing import Pool

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
FIG2 = os.path.join(os.path.abspath(os.environ.get("RADCONF_FIGURES", os.path.join(REPO, "figures_out"))), "fig2")

BLOWUP = 1e4
T_LONG = 200.0
R_LIN = np.linspace(0.5, 100.0, 200)
R_LOG = np.logspace(0, 5, 101)


def fib_sphere(n):
    k = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * k / n)
    th = np.pi * (1 + 5 ** 0.5) * k
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)


U = fib_sphere(4096)


def activation(model_id):
    """Activation of a Lorenz factorial model, read from the campaign config (system_overrides.S5: ReLU)."""
    import yaml
    cfg = yaml.safe_load(open(os.path.join(REPO, "configs", "factorial.yaml")))
    over = cfg.get("system_overrides", {}).get("S5", {}).get("models", {}).get(model_id, {})
    return over.get("activation", cfg["models"][model_id].get("activation", "tanh"))


def build(pt):
    from radconf.models.mlp import MLP
    net = MLP(3, 3, hidden=pt["hidden"], depth=pt["depth"], activation=activation(pt["model_id"]))
    sd = {k[len("net."):]: v for k, v in pt["state_dict"].items() if k.startswith("net.")}
    net.load_state_dict(sd)
    net.eval()
    return net


def f_true(x):
    s, r, b = 10.0, 28.0, 8.0 / 3.0
    return np.stack([s * (x[:, 1] - x[:, 0]), x[:, 0] * (r - x[:, 2]) - x[:, 1], x[:, 0] * x[:, 1] - b * x[:, 2]], 1)


def radial(net, c, radii):
    out = {k: np.zeros(len(radii)) for k in ["mean", "frac_out", "max", "err", "cos"]}
    with torch.no_grad():
        for i, R in enumerate(radii):
            y = R * U
            x = c + y
            fm = net(torch.as_tensor(x, dtype=torch.float32)).double().numpy()
            ft = f_true(x)
            rad = np.sum(y * fm, 1) / R ** 2
            out["mean"][i] = rad.mean()
            out["frac_out"][i] = np.mean(rad > 0)
            out["max"][i] = rad.max()
            out["err"][i] = np.sqrt(np.mean(np.sum((fm - ft) ** 2, 1)) / np.mean(np.sum(ft ** 2, 1)))
            out["cos"][i] = np.mean(np.sum(fm * ft, 1) / (np.linalg.norm(fm, axis=1) * np.linalg.norm(ft, axis=1) + 1e-30))
    return out


def one(path):
    torch.set_num_threads(1)
    from radconf.integrators import integrate
    run = os.path.basename(path)[:-3]
    dst = os.path.join(FIG2, "diag", f"{run}.npz")
    if os.path.exists(dst):
        return run, "skip"
    pt = torch.load(path, weights_only=False)
    net = build(pt)
    dt2 = 2 * pt["dt"]
    t = np.arange(0, T_LONG + 1e-9, dt2)
    with torch.no_grad():
        traj, _ = integrate(net, torch.as_tensor(pt["long_x0"], dtype=torch.float32),
                            torch.as_tensor(t, dtype=torch.float32), method="rk4", use_torchdiffeq=True)
    arr = traj.transpose(0, 1).numpy()                      # [36, T, 3]
    nrm = np.linalg.norm(arr.astype(np.float64), axis=2)
    nrm = np.where(np.isfinite(nrm), nrm, np.inf)
    i40 = int(round(40.0 / dt2))
    cross = np.array([t[np.argmax(row > BLOWUP)] if (row > BLOWUP).any() else np.nan for row in nrm])
    coarse = slice(None, None, 5)
    fine_end = int(round(8.0 / dt2)) + 1
    X = pt["train_X"].reshape(-1, 3)
    c0 = X.mean(0)
    res = dict(t=t[coarse], norm_coarse=nrm[:, coarse].astype(np.float32), t_fine=t[:fine_end],
               norm_fine=nrm[:, :fine_end].astype(np.float32), peak=nrm.max(1), t_peak=t[np.argmax(nrm, 1)],
               peak40=nrm[:, :i40 + 1].max(1), norm40=nrm[:, i40], norm200=nrm[:, -1], cross=cross,
               finite=np.isfinite(nrm).all(1), long_x0=pt["long_x0"], c0=c0,
               R_data=float(np.linalg.norm(X - c0, axis=1).max()), r_lin=R_LIN, r_log=R_LOG)
    for cname, c in [("o", np.zeros(3)), ("c", c0)]:
        for gname, radii in [("lin", R_LIN), ("log", R_LOG)]:
            for k, v in radial(net, c, radii).items():
                res[f"{cname}_{gname}_{k}"] = v
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    np.savez_compressed(dst, **res)
    return run, "ok"


if __name__ == "__main__":
    paths = sorted(glob.glob(os.path.join(FIG2, "models", "S5__*.pt")))
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    with Pool(n) as p:
        for run, st in p.imap_unordered(one, paths):
            print(run, st, flush=True)
