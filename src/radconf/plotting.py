"""Figure generation. Every figure is wrapped so one failure does not abort the report."""
from __future__ import annotations
import os
import traceback
from typing import Dict, Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .aggregate import summarize
from .models import MODEL_LABELS
from .systems import get_system, integrate_truth

MODEL_ORDER = ["unc", "wd", "l0", "l1", "l2", "l3a", "l3b", "l3c", "l4"]
_CMAP = plt.get_cmap("tab10")
COLOR = {m: _CMAP(i % 10) for i, m in enumerate(MODEL_ORDER)}
LSTYLE = {m: "--" if m == "wd" else "-" for m in MODEL_ORDER}  # weight-decay dashed


def _true_long_norm(system):
    """Median ||x(t)|| of the TRUE system, on/near the attractor (reference overlay).
    Integrated from near-attractor ICs with a fine step: the true fields are steep far out,
    so far ICs would need an adaptive/tiny step; the attractor level is what we want to show."""
    so = get_system(system)
    rng = np.random.default_rng(0)
    x0 = so.sample_ic("interp", 24, rng)
    dt = min(0.01, so.meta["dt"])
    t = np.arange(0, so.meta["T_long"] + 1e-9, dt)
    tr = integrate_truth(so, x0, t)
    return t, np.median(np.linalg.norm(tr, axis=2), axis=0)


def _true_radius(system):
    """Attractor radius of the TRUE system (tail sup-norm from near-attractor ICs)."""
    so = get_system(system)
    rng = np.random.default_rng(0)
    x0 = so.sample_ic("interp", 24, rng)
    dt = min(0.01, so.meta["dt"])
    t = np.arange(0, so.meta["T_long"] + 1e-9, dt)
    tr = integrate_truth(so, x0, t)
    nn = np.linalg.norm(tr, axis=2)
    return float(np.nanmax(nn[:, int(0.7 * len(t)):]))
SYS_TITLES = {"S1": "Linear spiral", "S2": "Van der Pol", "S3": "Hopf",
              "S4": "Double-well+rot", "S5": "Lorenz",
              "S6:S3": "Divergence (Hopf)", "S6:S4": "Divergence (double-well)"}


def _run_dir(df, system, model, seed=0, regime="core"):
    q = df[(df.system == system) & (df.model == model) & (df.regime == regime)]
    if "seed" in q and (q.seed == seed).any():
        q = q[q.seed == seed]
    if len(q) == 0:
        return None
    return q.iloc[0]["run_dir"]


def _load_npz(run_dir):
    if run_dir is None:
        return None
    p = os.path.join(run_dir, "rollouts.npz")
    if not os.path.exists(p):
        return None
    return np.load(p, allow_pickle=True)


def _safe(fn):
    def wrap(*a, **k):
        try:
            return fn(*a, **k)
        except Exception:
            print(f"[plot] {fn.__name__} failed:\n{traceback.format_exc()}")
            return None
    return wrap


def systems_in(df, regime="core"):
    return [s for s in ["S1", "S2", "S3", "S4", "S5", "S6:S3", "S6:S4"]
            if s in set(df[df.regime == regime].system)]


def models_in(df, regime="core"):
    present = set(df[df.regime == regime].model)
    return [m for m in MODEL_ORDER if m in present]


# ----------------------------- figures -----------------------------

@_safe
def fig_phase(df, fig_dir, system):
    """Phase portraits for the true field and EVERY model present, in a grid."""
    models = [m for m in MODEL_ORDER if _run_dir(df, system, m) is not None]
    if not models:
        return None
    ref = _load_npz(_run_dir(df, system, models[0]))
    if ref is None or "grid" not in ref:
        return None
    g = ref["grid"]
    X, Y = np.meshgrid(g, g)
    ft = ref["f_true_grid"]
    panels = ["__true__"] + models
    ncol = 5
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.6 * ncol, 2.7 * nrow), squeeze=False)
    axes = axes.ravel()
    for ax, p in zip(axes, panels):
        if p == "__true__":
            ax.streamplot(X, Y, ft[:, :, 0], ft[:, :, 1], color="0.35", density=0.9, linewidth=0.5)
            ax.set_title("True", fontsize=9, fontweight="bold")
        else:
            d = _load_npz(_run_dir(df, system, p))
            if d is None or "f_model_grid" not in d:
                ax.set_visible(False)
                continue
            fm = d["f_model_grid"]
            ax.streamplot(X, Y, fm[:, :, 0], fm[:, :, 1], color=COLOR[p], density=0.9, linewidth=0.5)
            row = df[(df.system == system) & (df.model == p) & (df.regime == "core")]
            rr = float(row["measured_radius"].mean()) if len(row) else np.nan
            if np.isfinite(rr) and rr < g.max() * 1.5:
                ax.add_patch(plt.Circle((0, 0), rr, fill=False, ls="--", color="k", lw=0.9))
            ax.set_title(MODEL_LABELS[p], fontsize=8)
    for ax in axes[:len(panels)]:
        ax.set_xlim(g.min(), g.max()); ax.set_ylim(g.min(), g.max())
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for ax in axes[len(panels):]:
        ax.set_visible(False)
    fig.suptitle(f"Phase portraits: {SYS_TITLES.get(system, system)}  "
                 f"(dashed = measured absorbing ball)", y=1.005, fontsize=11)
    fig.tight_layout()
    path = os.path.join(fig_dir, f"phase_{system.replace(':', '_')}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)
    return path


@_safe
def fig_radial(df, fig_dir, system):
    ms = models_in(df)
    fig, ax = plt.subplots(figsize=(6, 4))
    plotted = False
    for m in ms:
        d = _load_npz(_run_dir(df, system, m))
        if d is None or "radial_radii" not in d:
            continue
        ax.plot(d["radial_radii"], d["radial_r_model"], color=COLOR[m], ls=LSTYLE[m],
                label=MODEL_LABELS[m], lw=1.3)
        plotted = True
    if plotted and d is not None and "radial_r_true" in d:
        ax.plot(d["radial_radii"], d["radial_r_true"], "k--", lw=1.8, label="True")
    ax.axhline(0, color="0.6", lw=0.8)
    ax.set_yscale("symlog")  # true field is quartic-steep; learned fields are mild
    ax.set_xlabel("||x||"); ax.set_ylabel("mean r(x) = x·f(x)  (symlog)")
    ax.set_title(f"Radial field vs radius: {SYS_TITLES.get(system, system)}")
    ax.legend(fontsize=7, ncol=2)
    if not plotted:
        plt.close(fig); return None
    fig.tight_layout()
    path = os.path.join(fig_dir, f"radial_{system.replace(':','_')}.png")
    fig.savefig(path, dpi=150); plt.close(fig)
    return path


@_safe
def fig_long_norm(df, fig_dir, system):
    ms = models_in(df)
    fig, ax = plt.subplots(figsize=(6, 4))
    ok = False
    for m in ms:
        d = _load_npz(_run_dir(df, system, m))
        if d is None or "long_norm" not in d:
            continue
        t = d["long_t"]; norms = d["long_norm"]
        ax.plot(t, np.nanmedian(norms, axis=0), color=COLOR[m], ls=LSTYLE[m],
                label=MODEL_LABELS[m], lw=1.3)
        ok = True
    if not ok:
        plt.close(fig); return None
    try:
        tt, tn = _true_long_norm(system)
        ax.plot(tt, tn, color="black", ls=(0, (5, 2)), lw=2.0, label="True")
    except Exception:
        pass
    ax.set_yscale("log")
    ax.set_xlabel("t"); ax.set_ylabel("||x(t)|| (median over far ICs)")
    ax.set_title(f"Long rollouts from far ICs: {SYS_TITLES.get(system, system)}")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    path = os.path.join(fig_dir, f"longnorm_{system.replace(':','_')}.png")
    fig.savefig(path, dpi=150); plt.close(fig)
    return path


@_safe
def fig_error_time(df, fig_dir, system):
    ms = models_in(df)
    fig, ax = plt.subplots(figsize=(6, 4))
    ok = False
    tend = None
    for m in ms:
        d = _load_npz(_run_dir(df, system, m))
        if d is None or "err_vs_time" not in d:
            continue
        ax.plot(d["t_ext"], np.clip(d["err_vs_time"], 1e-4, 1e3), color=COLOR[m], ls=LSTYLE[m],
                label=MODEL_LABELS[m], lw=1.2)
        tend = float(d["t_train_end"]); ok = True
    if not ok:
        plt.close(fig); return None
    if tend is not None:
        ax.axvline(tend, color="0.5", ls=":", lw=1.0)
        ax.text(tend, ax.get_ylim()[1], " train horizon", fontsize=7, va="top")
    ax.set_yscale("log"); ax.set_xlabel("t"); ax.set_ylabel("normalized error")
    ax.set_title(f"Error vs time: {SYS_TITLES.get(system, system)}")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    path = os.path.join(fig_dir, f"errtime_{system.replace(':','_')}.png")
    fig.savefig(path, dpi=150); plt.close(fig)
    return path


@_safe
def fig_cert_vs_meas(df, fig_dir):
    cert_models = ["l3a", "l3b", "l3c"]
    sub = df[(df.regime == "core") & (df.model.isin(cert_models))]
    if sub.empty:
        return None
    systems = [s for s in ["S1", "S2", "S3", "S4", "S5", "S6:S4", "S6:S3"] if s in set(sub.system)]
    fig, ax = plt.subplots(figsize=(7, 4))
    width = 0.12
    x = np.arange(len(systems))
    for j, m in enumerate(cert_models):
        cert = [df[(df.system == s) & (df.model == m)]["certified_radius"].mean() for s in systems]
        meas = [df[(df.system == s) & (df.model == m)]["measured_radius"].mean() for s in systems]
        ax.bar(x + (j - 1) * 2 * width, cert, width, color=COLOR[m], alpha=0.5,
               label=f"{m} certified")
        ax.bar(x + (j - 1) * 2 * width + width, meas, width, color=COLOR[m],
               label=f"{m} measured")
    for k, s in enumerate(systems):
        try:
            tr = _true_radius(s)
            ax.plot([x[k] - 3 * width, x[k] + 3 * width], [tr, tr], color="k", lw=1.4)
        except Exception:
            pass
    ax.plot([], [], color="k", lw=1.4, label="true attractor radius")
    ax.set_xticks(x); ax.set_xticklabels([SYS_TITLES.get(s, s) for s in systems], rotation=20, fontsize=8)
    ax.set_ylabel("radius"); ax.set_title("Certified vs measured vs true absorbing radius")
    ax.legend(fontsize=6, ncol=3)
    fig.tight_layout()
    path = os.path.join(fig_dir, "cert_vs_meas.png")
    fig.savefig(path, dpi=150); plt.close(fig)
    return path


@_safe
def fig_heatmap(df, fig_dir, metric, title, log=False):
    s = summarize(df, metric, by=("system", "model"), regime="core")
    if s.empty:
        return None
    piv = s.pivot(index="system", columns="model", values=f"{metric}_mean")
    piv = piv.reindex(index=[r for r in ["S1", "S2", "S3", "S4", "S5", "S6:S3", "S6:S4"] if r in piv.index],
                      columns=[c for c in MODEL_ORDER if c in piv.columns])
    vals = piv.values.astype(float)
    disp = np.log10(np.clip(vals, 1e-6, None)) if log else vals
    fig, ax = plt.subplots(figsize=(1.1 * piv.shape[1] + 2, 0.6 * piv.shape[0] + 2))
    im = ax.imshow(disp, cmap="viridis", aspect="auto")
    ax.set_xticks(range(piv.shape[1])); ax.set_xticklabels(piv.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(piv.shape[0])); ax.set_yticklabels(piv.index, fontsize=8)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = vals[i, j]
            ax.text(j, i, "n/a" if not np.isfinite(v) else f"{v:.2g}",
                    ha="center", va="center", color="w", fontsize=6)
    ax.set_title(title + (" (log10)" if log else ""))
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    path = os.path.join(fig_dir, f"heatmap_{metric}.png")
    fig.savefig(path, dpi=150); plt.close(fig)
    return path


@_safe
def fig_lorenz(df, fig_dir):
    m = None
    for cand in ["l1", "l0", "l2", "l4", "unc", "l3b", "l3c"]:
        if _run_dir(df, "S5", cand) is not None:
            m = cand; break
    d = _load_npz(_run_dir(df, "S5", m)) if m else None
    if d is None or "lorenz_pred" not in d:
        return None
    tp = d["lorenz_pred"]; tt = d["lorenz_true"]
    fig = plt.figure(figsize=(10, 3.2))
    ax1 = fig.add_subplot(1, 3, 1); ax1.plot(tt[:, 0], tt[:, 2], "k", lw=0.3); ax1.set_title("True (x-z)")
    ax2 = fig.add_subplot(1, 3, 2); ax2.plot(tp[:, 0], tp[:, 2], color=COLOR.get(m, "C0"), lw=0.3)
    ax2.set_title(f"Learned {m} (x-z)")
    ax3 = fig.add_subplot(1, 3, 3)
    for k, lab in enumerate("xyz"):
        ax3.hist(tt[:, k], bins=40, histtype="step", color="k", density=True)
        ax3.hist(tp[:, k], bins=40, histtype="step", color=COLOR.get(m, "C0"), density=True, ls="--")
    ax3.set_title("Marginals (solid=true)")
    for ax in (ax1, ax2):
        ax.set_xlabel("x"); ax.set_ylabel("z")
    fig.tight_layout()
    path = os.path.join(fig_dir, "lorenz.png")
    fig.savefig(path, dpi=150); plt.close(fig)
    return path


@_safe
def fig_robustness(df, fig_dir):
    paths = []
    for regime, xcol, xlabel in [("noise", "cfg_noise_sigma", "noise sigma"),
                                 ("data_frac", "cfg_data_fraction", "data fraction")]:
        sub = df[df.regime == regime]
        if sub.empty:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for ax, met, mt in zip(axes, ["extrap_space_nrmse", "divergence_prob"],
                               ["extrap-space NRMSE", "divergence prob"]):
            for m in models_in(df, regime):
                g = sub[sub.model == m]
                if xcol not in g:
                    continue
                xs = sorted(g[xcol].dropna().unique())
                ys = [g[g[xcol] == xv][met].replace([np.inf, -np.inf], np.nan).mean() for xv in xs]
                ax.plot(xs, ys, "o-", color=COLOR.get(m, "C0"), label=MODEL_LABELS.get(m, m))
            ax.set_xlabel(xlabel); ax.set_ylabel(mt); ax.legend(fontsize=7)
        fig.suptitle(f"Robustness: {regime}")
        fig.tight_layout()
        p = os.path.join(fig_dir, f"robustness_{regime}.png")
        fig.savefig(p, dpi=150); plt.close(fig); paths.append(p)
    return paths or None


@_safe
def fig_ablation(df, fig_dir):
    sub = df[df.regime == "ablation"]
    if sub.empty or "cfg_lambda_max" not in sub or "cfg_R_far_penalty" not in sub:
        return None
    fig, ax = plt.subplots(figsize=(6, 4))
    for m in sorted(sub.model.unique()):
        g = sub[sub.model == m]
        piv = g.pivot_table(index="cfg_lambda_max", columns="cfg_R_far_penalty",
                            values="divergence_prob", aggfunc="mean")
        for rf in piv.columns:
            ax.plot(piv.index, piv[rf], "o-", label=f"{m}, R_far={rf}")
    ax.set_xscale("log"); ax.set_xlabel("lambda_max"); ax.set_ylabel("divergence prob")
    ax.set_title("Ablation: penalty weight x far-field radius (S6)")
    ax.legend(fontsize=6)
    fig.tight_layout()
    path = os.path.join(fig_dir, "ablation.png")
    fig.savefig(path, dpi=150); plt.close(fig)
    return path


@_safe
def fig_iss(df, fig_dir, system="S3"):
    ms = models_in(df)
    fig, ax = plt.subplots(figsize=(6, 4))
    ok = False
    for m in ms:
        d = _load_npz(_run_dir(df, system, m))
        if d is None or "iss_u" not in d:
            continue
        ax.plot(d["iss_u"], d["iss_radius"], "o-", color=COLOR[m], label=MODEL_LABELS[m])
        ok = True
    if not ok:
        plt.close(fig); return None
    ax.set_xlabel("||u|| (constant input)"); ax.set_ylabel("measured radius")
    ax.set_title(f"Input-to-state: absorbing radius vs input ({SYS_TITLES.get(system, system)})")
    ax.legend(fontsize=7)
    fig.tight_layout()
    path = os.path.join(fig_dir, f"iss_{system.replace(':','_')}.png")
    fig.savefig(path, dpi=150); plt.close(fig)
    return path


@_safe
def fig_sampling(df, fig_dir, system):
    if system.startswith("S5"):
        return None
    so = get_system(system)
    rng = np.random.default_rng(0)
    interp = so.sample_ic("interp", 200, rng)
    extrap = so.sample_ic("extrap", 100, rng)
    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    ax.scatter(interp[:, 0], interp[:, 1], s=9, c="tab:blue", alpha=0.5, label="train / interp ICs")
    ax.scatter(extrap[:, 0], extrap[:, 1], s=9, c="tab:red", alpha=0.5, label="extrapolation ICs (far)")
    ax.add_patch(plt.Circle((0, 0), so.meta["R_op"], fill=False, ls="--", color="tab:blue"))
    ax.add_patch(plt.Circle((0, 0), so.meta["R_far_lo"], fill=False, ls=":", color="tab:red"))
    ax.add_patch(plt.Circle((0, 0), so.meta["R_far_hi"], fill=False, ls=":", color="tab:red"))
    ax.set_aspect("equal")
    ax.set_title(f"Initial-condition sampling: {SYS_TITLES.get(system, system)}")
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.legend(fontsize=7)
    fig.tight_layout()
    p = os.path.join(fig_dir, f"sampling_{system.replace(':', '_')}.png")
    fig.savefig(p, dpi=150); plt.close(fig)
    return p


@_safe
def fig_lorenz_all(df, fig_dir):
    """Learned Lorenz attractor (x-z projection) for the true field and every model."""
    models = [m for m in MODEL_ORDER if _run_dir(df, "S5", m) is not None]
    if not models:
        return None
    ref = None
    for m in models:
        d = _load_npz(_run_dir(df, "S5", m))
        if d is not None and "lorenz_true" in d:
            ref = d["lorenz_true"]
            break
    panels = ["__true__"] + models
    ncol = 5
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.6 * ncol, 2.5 * nrow), squeeze=False)
    axes = axes.ravel()
    for ax, p in zip(axes, panels):
        if p == "__true__":
            if ref is not None:
                ax.plot(ref[:, 0], ref[:, 2], "k", lw=0.25)
            ax.set_title("True", fontsize=9, fontweight="bold")
        else:
            d = _load_npz(_run_dir(df, "S5", p))
            w = df[(df.system == "S5") & (df.model == p) & (df.regime == "core")]["lorenz_wasserstein_mean"].mean()
            if d is not None and "lorenz_pred" in d:
                tp = d["lorenz_pred"]
                ax.plot(tp[:, 0], tp[:, 2], color=COLOR[p], lw=0.25)
                ax.set_title(f"{MODEL_LABELS[p]}\nW={w:.2g}" if np.isfinite(w) else MODEL_LABELS[p], fontsize=7)
            else:
                ax.set_title(f"{MODEL_LABELS[p]} (diverged)", fontsize=7)
        ax.set_xlabel("x", fontsize=7); ax.set_ylabel("z", fontsize=7); ax.tick_params(labelsize=6)
    for ax in axes[len(panels):]:
        ax.set_visible(False)
    fig.suptitle("Lorenz learned attractor (x-z): true field + all models (W = Wasserstein to true)",
                 y=1.01, fontsize=11)
    fig.tight_layout()
    path = os.path.join(fig_dir, "lorenz_all.png")
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)
    return path


def make_all_figures(df, fig_dir) -> Dict[str, Optional[str]]:
    os.makedirs(fig_dir, exist_ok=True)
    figs: Dict[str, Optional[str]] = {}
    for s in systems_in(df):
        if not s.startswith("S5"):
            figs[f"phase_{s}"] = fig_phase(df, fig_dir, s)
            figs[f"sampling_{s}"] = fig_sampling(df, fig_dir, s)
        figs[f"radial_{s}"] = fig_radial(df, fig_dir, s)
        figs[f"longnorm_{s}"] = fig_long_norm(df, fig_dir, s)
        figs[f"errtime_{s}"] = fig_error_time(df, fig_dir, s)
    figs["cert_vs_meas"] = fig_cert_vs_meas(df, fig_dir)
    figs["heatmap_interp"] = fig_heatmap(df, fig_dir, "interp_nrmse", "Interpolation NRMSE", log=True)
    figs["heatmap_extrap_space"] = fig_heatmap(df, fig_dir, "extrap_space_nrmse", "Extrapolation-in-space NRMSE", log=True)
    figs["heatmap_div"] = fig_heatmap(df, fig_dir, "divergence_prob", "Divergence probability")
    figs["heatmap_radial_neg"] = fig_heatmap(df, fig_dir, "radial_neg_frac_far", "Far-field r<=0 fraction")
    figs["lorenz"] = fig_lorenz(df, fig_dir)
    figs["lorenz_all"] = fig_lorenz_all(df, fig_dir)
    _lc = os.path.join(fig_dir, "lorenz_chaos.png")
    if os.path.exists(_lc):
        figs["lorenz_chaos"] = _lc
    rob = fig_robustness(df, fig_dir)
    if rob:
        for p in rob:
            figs[os.path.splitext(os.path.basename(p))[0]] = p
    figs["ablation"] = fig_ablation(df, fig_dir)
    figs["iss_S3"] = fig_iss(df, fig_dir, "S3")
    figs["iss_S4"] = fig_iss(df, fig_dir, "S4")
    return {k: v for k, v in figs.items() if v}
