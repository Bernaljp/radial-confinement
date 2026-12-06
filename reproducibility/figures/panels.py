"""Panel library of the paper's figures: one function per panel, drawn into axes made by layout.py, fig1.py
and fig2.py. Panel IDs (1A ... 7D) are those of an earlier draft; layouts_spec.py maps them to the paper's letters.
Counts (pairs, seeds, runs) are read from the records (figlib.records()); numbers go to NUM["figK"] and
write_numbers() writes them to RADCONF_FIGURES/numbers/figK.json.
"""
import functools
import json
import os
import pickle
import sys
from types import SimpleNamespace

import numpy as np
import matplotlib.pyplot as plt
import yaml
from matplotlib.colors import LogNorm, Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
from scipy.stats import pearsonr, spearmanr

import figlib as F
import theory_systems as T

from radconf.radial_dominance import bound_radius, oracle_constants  # noqa: E402
from radconf.systems import get_system, generate_data  # noqa: E402

NUM = {f"fig{k}": {} for k in range(1, 8)}


def counts(fig, **kw):
    NUM[fig].setdefault("counts", {}).update(kw)


# ---------------------------------------------------------------- helpers
_PFILE = os.path.join(F.THEORY, "profiles.pkl")
_PROF = pickle.load(open(_PFILE, "rb")) if os.path.exists(_PFILE) else {}


def profile(name, radii, **kw):
    """theory_systems.profile, cached per radius (each radius is an independent ascent with seed 0)."""
    out = []
    for r in np.atleast_1d(np.asarray(radii, float)):
        key = (name, float(r), tuple(sorted(kw.items())))
        if key not in _PROF:
            _PROF[key] = float(T.profile(name, [float(r)], **kw)[0])
        out.append(_PROF[key])
    return np.array(out)


def ax_inches(ax):
    W, H = ax.figure.get_size_inches()
    bb = ax.get_position()
    return bb.width * W, bb.height * H


def anchor(ax, dx_in, dy_in, ref="tl"):
    """Axes-fraction coordinates of a point dx_in, dy_in (inches) from the axes' top-left (or top-right) corner."""
    w, h = ax_inches(ax)
    x0 = 0.0 if ref == "tl" else 1.0
    return x0 + dx_in / w, 1.0 + dy_in / h


def iqr_cross(ax, xm, ym, xq, yq, color, zorder=5):
    """Interquartile ranges as a cross with end caps, drawn over the marker in a darker shade of the model color, so
    that ranges shorter than the marker stay visible. A range of zero width (a model identical to vanilla in every
    pair) has nothing to draw and is left out; the captions say so."""
    from matplotlib.colors import to_rgb
    dk = tuple(0.62 * np.asarray(to_rgb(color)))
    kw = dict(fmt="none", ecolor=dk, elinewidth=0.8, capsize=1.7, capthick=0.8, zorder=zorder)
    if xq[1] > xq[0]:
        ax.errorbar([xm], [ym], xerr=[[xm - xq[0]], [xq[1] - xm]], **kw)
    if yq[1] > yq[0]:
        ax.errorbar([xm], [ym], yerr=[[ym - yq[0]], [yq[1] - ym]], **kw)


def header_legend(axes, header_y, handles, ncol, fontsize):
    """Model legend on the same line as the row header (right-aligned at the last axes, vertically centered on the
    header text), so it reads as part of that row."""
    w, h = ax_inches(axes[0])
    dy = (header_y - 1.0) * h + 0.055
    axes[-1].legend(handles=handles, loc="center right", bbox_to_anchor=anchor(axes[-1], 0.0, dy, "tr"), ncol=ncol,
                    fontsize=fontsize, handletextpad=0.1, columnspacing=0.9, borderaxespad=0.0, borderpad=0.0,
                    labelspacing=0.25)


def write_numbers(merge=False):
    """Write numbers/<data>/figK.json; merge=True (partial builds) keeps the keys of panels not drawn this time."""
    for k, v in NUM.items():
        if not v:
            continue
        path = os.path.join(F.NUMS, f"{k}.json")
        if merge and os.path.exists(path):
            old = json.load(open(path))
            for key, val in v.items():
                if key == "counts" and isinstance(old.get(key), dict):
                    old[key].update(val)
                else:
                    old[key] = val
            v = old
        F.write_numbers(k, v)
    with open(_PFILE, "wb") as f:
        pickle.dump(_PROF, f)


def npairs(tab, system, model):
    return int(len(tab[(tab.system == system) & (tab.model == model)]))


# ================================================================= Fig. 1 (theory, no learning)
def p1A(ax, letter="A", lx=-0.04, ly=1.0):
    L = 2.05
    g = np.linspace(-L, L, 41)
    GX, GY = np.meshgrid(g, g)
    P = np.stack([GX.ravel(), GY.ravel()], 1)
    V = T.f_hopf(T._t(P)).numpy()
    ax.streamplot(GX, GY, V[:, 0].reshape(GX.shape), V[:, 1].reshape(GX.shape), color="#d2d2d2", density=0.85,
                  linewidth=0.5, arrowsize=0.5)
    R = np.sqrt(0.5)
    ax.add_patch(Circle((0, 0), R, fc="#f1f1f1", ec=F.INK, lw=0.8, ls=(0, (3, 2)), zorder=2))
    traj = T.simulate(T.f_hopf, np.array([[-1.95, -0.55]]), 14.0, 0.01)[:, 0, :]
    ax.plot(traj[:, 0], traj[:, 1], color=F.INK, lw=0.9, zorder=3)
    k = 60
    ax.add_patch(FancyArrowPatch(traj[k], traj[k + 3], arrowstyle="-|>", mutation_scale=7, color=F.INK, lw=0, zorder=3))
    ang, r0 = np.deg2rad(30), 1.6
    y = r0 * np.array([np.cos(ang), np.sin(ang)])
    Fy = T.f_hopf(T._t(y[None])).numpy()[0]
    yh = y / r0
    Fr = float(Fy @ yh)                      # radial component, y^T F = r F_r
    Fperp = Fy - Fr * yh
    s = 0.2                                   # display scale for the force arrows
    CR, CT = "#b2182b", "#2166ac"
    ax.plot([0, y[0]], [0, y[1]], color=F.MUTED, lw=0.7, zorder=4)
    ax.scatter([0, y[0]], [0, y[1]], s=8, color=F.INK, zorder=6)
    for vec, col, lw in [(Fy, F.INK, 1.1), (Fr * yh, CR, 1.3), (Fperp, CT, 1.3)]:
        ax.add_patch(FancyArrowPatch(y, y + s * vec, arrowstyle="-|>", mutation_scale=8, color=col, lw=lw,
                                     shrinkA=0, shrinkB=0, zorder=6))
    for a_, b_ in [(Fr * yh, Fy), (Fperp, Fy)]:
        ax.plot([y[0] + s * a_[0], y[0] + s * b_[0]], [y[1] + s * a_[1], y[1] + s * b_[1]], color=F.FAINT, lw=0.6,
                ls=(0, (2, 2)), zorder=5)
    ax.text(0.07, -0.2, r"$x^*$", fontsize=8, color=F.INK, zorder=7)
    ax.text(0.3 * y[0] - 0.08, 0.3 * y[1] + 0.06, r"$y$", fontsize=8, color=F.MUTED, zorder=7)
    tipF, tipT = y + s * Fy, y + s * Fperp
    ax.text(tipF[0] - 0.05, tipF[1] + 0.07, r"$F$", fontsize=8.5, color=F.INK, ha="right", zorder=7)
    mid = y + 0.5 * s * Fr * yh
    ax.text(mid[0] + 0.1, mid[1] - 0.08, r"$F_r\,\hat y$", fontsize=8.5, color=CR, ha="left", va="top", zorder=7)
    ax.text(tipT[0] + 0.05, tipT[1] + 0.04, r"$F_\perp$", fontsize=8.5, color=CT, ha="left", zorder=7)
    ax.text(-R * 0.75, R * 0.75 + 0.05, r"$R$", fontsize=8, color=F.INK, ha="right", zorder=7)
    ax.text(0.0, L - 0.06, r"$V=\frac{1}{2}\Vert y\Vert^2,\qquad \dot V=y^{\top}\!F=r\,F_r$", ha="center", va="top",
            fontsize=7.6, color=F.INK, zorder=8, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none"))
    ax.set_xlim(-L, L); ax.set_ylim(-L, L); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("radial and tangential parts", fontsize=7.2)
    F.panel(ax, letter, x=lx, y=ly)
    NUM["fig1"]["A"] = {"point_r": r0, "F_r": Fr, "F_perp_norm": float(np.linalg.norm(Fperp))}


def p1B(ax, letter="B", lx=-0.085, ly=1.02):
    order = ["CHN", "MHN", "S7", "S3", "S5"]
    names = {"CHN": "continuous Hopfield (3 units)", "MHN": "modern Hopfield, reduced (10 units)",
             "S7": "random network (64 units)", "S3": "Hopf oscillator", "S5": r"Lorenz, about $(0,0,\sigma+\rho)$"}
    xr = np.geomspace(0.06, 12, 48)
    NUM["fig1"]["B"] = {}
    for nm in order:
        f, n, c, an = T.SYSTEMS[nm]
        C, D, E, p, q = an
        Rs = T.r_star(*an)
        radii = xr * Rs
        h = profile(nm, radii, k=512, steps=250)
        yn = h / (C * radii ** q)
        ax.plot(xr, np.clip(yn, -2, 3), color=F.SC[nm], lw=1.4, label=names[nm], zorder=3)
        # crossing radius of the numerical supremum, refined by bisection on r / R*
        lo, hi = xr[np.where(yn >= 0)[0][-1]], xr[np.where(yn >= 0)[0][-1] + 1]
        for _ in range(18):
            mid = np.sqrt(lo * hi)
            if profile(nm, [mid * Rs], k=512, steps=250)[0] >= 0:
                lo = mid
            else:
                hi = mid
        NUM["fig1"]["B"][nm] = {"R_star": Rs, "C": C, "D": D, "p": p, "q": q, "numeric_cross": float(hi * Rs),
                                "numeric_cross_over_Rstar": float(hi)}
    ax.plot(xr, -1 + 1 / xr, color=F.MUTED, lw=0.9, ls=(0, (3, 2)), zorder=2)
    ax.plot(xr, np.clip(-1 + 1 / xr ** 2, -2, 3), color=F.MUTED, lw=0.9, ls=(0, (1, 1.6)), zorder=2)
    ax.axhspan(-1.35, 0, color="#f4f6f8", zorder=0)
    ax.axhline(0, color=F.MUTED, lw=0.7)
    ax.axvline(1, color=F.INK, lw=0.8, ls=(0, (1, 2)))
    ax.text(0.95, -1.27, r"$R^*$", fontsize=8, color=F.INK, ha="right", va="bottom")
    ax.text(0.068, -0.55, r"$h<0$: inward" + "\nin every direction", fontsize=6.6, color=F.MUTED, ha="left", va="center")
    ax.text(11.5, 0.08, r"$h>0$: outward in at least one direction", fontsize=6.6, color=F.MUTED, ha="right", va="bottom")
    ax.set_xscale("log")
    ax.set_xlim(0.06, 12); ax.set_ylim(-1.35, 2.0)
    ax.set_xticks([0.1, 0.3, 1, 3, 10], ["0.1", "0.3", "1", "3", "10"])
    ax.minorticks_off()
    ax.set_title(r"normalized radial profile, $h(r)=\mathrm{sup}_{\Vert y\Vert=r}\,y^{\top}\!F$", pad=6)
    F.labels(ax, title=None,
             ylabel=r"$h(r)/(C\,r^{q})$", xlabel=r"$r/R^*$ (radius over the analytic crossover radius)")
    hs, ls_ = ax.get_legend_handles_labels()
    hs += [plt.Line2D([], [], color=F.MUTED, lw=0.9, ls=(0, (3, 2))),
           plt.Line2D([], [], color=F.MUTED, lw=0.9, ls=(0, (1, 1.6)))]
    ls_ += [r"analytic bound, $q=2$", r"analytic bound, $q=4$ (Hopf, exact)"]
    ax.legend(hs, ls_, loc="upper right", bbox_to_anchor=(1.0, 1.0), handlelength=2.0, borderaxespad=0.2,
              labelspacing=0.3)
    F.panel(ax, letter, x=lx, y=ly)


def p1C(ax, letter="C", lx=-0.2, ly=1.02, two_line_labels=False):
    """two_line_labels: break the two 'about the origin' labels, for narrow layouts where the dotted Lorenz curve
    would cross them (the labels then start beyond r = 40, where that curve is already below both lines)."""
    rr = np.geomspace(1, 1000, 30)
    hl0 = profile("S5_origin", rr, k=256, steps=200) / rr ** 2
    hl = profile("S5", rr, k=256, steps=200) / rr ** 2
    hv = profile("S2", rr, k=128, steps=150) / rr ** 2
    ax.axhspan(-3, 0, color="#f4f6f8", zorder=0)
    ax.axhline(0, color=F.MUTED, lw=0.7)
    ax.plot(rr, hl0, color=F.SC["S5"], lw=1.4, zorder=3)
    ax.plot(rr, hl, color=F.SC["S5"], lw=1.3, ls=(0, (1, 1.2)), zorder=3)
    ax.plot(rr, hv, color=F.SC["S2"], lw=1.4, zorder=3)
    ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=1.0, linscale=0.6)
    ax.set_ylim(-3, 60); ax.set_xlim(1, 1000)
    ax.set_yticks([-1, 0, 1, 10], ["−1", "0", "1", "10"])
    ax.minorticks_off()
    sep = "\n" if two_line_labels else " "
    kw = dict(linespacing=1.05) if two_line_labels else {}     # v13 rendering untouched for one-line labels
    ax.text(990, 17.5, f"Lorenz,{sep}about the origin", fontsize=6.8, color=F.SC["S5"], va="bottom", ha="right", **kw)
    ax.text(990, 1.15, f"Van der Pol,{sep}about the origin", fontsize=6.8, color=F.SC["S2"], va="bottom", ha="right",
            **kw)
    ax.text(990, -1.25, r"Lorenz, about $(0,0,\sigma+\rho)$", fontsize=6.8, color=F.SC["S5"], va="top", ha="right")
    F.labels(ax, title="where the condition fails", ylabel=r"$h(r)/r^2$", xlabel=r"radius $r$")
    F.panel(ax, letter, x=lx, y=ly)
    NUM["fig1"]["C"] = {"lorenz_origin": float(np.median(hl0)), "vdp_origin": float(np.median(hv)),
                        "lorenz_shifted_at_1000": float(hl[-1])}


SPEC1D = [("CHN", "continuous Hopfield\ntwo stored states", 12.0, 0.01),
          ("S7", "random network\nchaos", 60.0, 0.02),
          ("S3", "Hopf\nlimit cycle", 30.0, 0.01),
          ("S5", "Lorenz\nchaos", 20.0, 0.002)]


@functools.lru_cache(None)
def _starts1d():
    """The v13 starts: default_rng(3) drew a (2, n) block for every system in SPEC1D order, the CHN block
    included (dict.get evaluated its default); CHN itself used the two fixed directions."""
    rng = np.random.default_rng(3)
    out = {}
    for nm, *_ in SPEC1D:
        drawn = rng.standard_normal((2, T.SYSTEMS[nm][1]))
        out[nm] = drawn
    out["CHN"] = np.array([[0.189, -0.198, 0.962], [-0.897, -0.442, 0.029]])
    return out


def p1DG(ax, j, letter, lx=-0.16, ly=1.04, title_sep=": "):
    """One of the four 'inside the ball' panels (v13 1D, 1E, 1F, 1G for j = 0, 1, 2, 3)."""
    nm, title, t_end, dt = SPEC1D[j]
    f, n, c, an = T.SYSTEMS[nm]
    Rs = T.r_star(*an)
    U0 = _starts1d()[nm]
    U0 = U0 / np.linalg.norm(U0, axis=1, keepdims=True)
    tr = T.simulate(f, c + 1.5 * Rs * U0, t_end, dt)
    tt = np.arange(tr.shape[0]) * dt
    for i, col in enumerate([F.SC[nm], F.MUTED]):
        ax.plot(tt, tr[:, i, 0] - c[0], color=col, lw=0.9, zorder=3 - i)
    late = tr[int(0.3 * len(tt)):, :, 0] - c[0]
    if nm in ("S7", "S5"):                 # zoom on the motion inside; the starts lie outside the plotted range
        lo_, hi_ = late.min(), late.max()
        pad = 0.25 * (hi_ - lo_)
        ax.set_ylim(lo_ - pad, hi_ + pad)
    NUM["fig1"].setdefault("D", {})[nm] = {
        "R_star": Rs, "late_radius_over_Rstar": float(np.linalg.norm(tr[int(0.5 * len(tt)):] - c, axis=2).max() / Rs),
        "endpoints": np.round(tr[-1], 3).tolist() if nm == "CHN" else None}
    ax.set_title(title.replace("\n", title_sep), fontsize=7.0, color=F.SC[nm])
    ax.set_xlabel("time", fontsize=6.6, labelpad=1)
    ax.set_ylabel(r"$x_1-x^*_1$", fontsize=6.8)
    ax.tick_params(labelsize=6)
    F.panel(ax, letter, x=lx, y=ly)


# ================================================================= Fig. 2 (Lorenz)
@functools.lru_cache(None)
def stream_check():
    """Rerun only (metrics.json has mb_hash and init_hash): cells of the factorial where the first 20 minibatches
    differ across models, and where a model's initial network differs from vanilla's (the Lipschitz contraction is
    parameterized differently, so it is counted apart). None for campaigns without the hashes (v13)."""
    import glob
    cells = {}
    for f in glob.glob(os.path.join(F.records(), F.CAMPAIGNS["factorial"], "*", "metrics.json")):
        m = json.load(open(f))["metrics"]
        if "mb_hash" not in m:
            return None
        rec = F._parse(os.path.basename(os.path.dirname(f)))
        cells.setdefault((rec["system"], rec["regime"], rec["width"], rec["seed"]), {})[rec["model"]] = \
            (m["mb_hash"], m["init_hash"])
    mb_bad = sum(len({h for h, _ in v.values()}) > 1 for v in cells.values())
    init_bad = sum(any(ih != v["unc"][1] for k, (_, ih) in v.items() if k != "l3b") for v in cells.values() if "unc" in v)
    l3b_same = sum(v["l3b"][1] == v["unc"][1] for v in cells.values() if "unc" in v and "l3b" in v)
    return {"cells": len(cells), "mb_mismatch": int(mb_bad), "init_mismatch": int(init_bad), "l3b_init_same": int(l3b_same)}


@functools.lru_cache(None)
def ctx2():
    df = F.factorial()
    lor = df[df.system == "S5"]
    u = lor[lor.model == "unc"].set_index(F.KEY)
    d = lor[lor.model == "rdf"].set_index(F.KEY)
    ratio = (d.extrap_space_nrmse / u.extrap_space_nrmse.reindex(d.index)).sort_values()
    rank = len(ratio) // 2                       # the median pair, never the best one
    cell = ratio.index[rank]
    _, regime, width, seed = cell
    NUM["fig2"]["median_pair"] = {"regime": regime, "width": int(width), "seed": int(seed), "ratio": float(ratio.loc[cell])}
    cfg = yaml.safe_load(open(F.FACT_CONFIG))
    data = generate_data(get_system("S5"), cfg.get("data", {}), seed=int(seed))
    X = data["train"]["X"].reshape(-1, 3)
    pair = u[["extrap_space_nrmse", "divergence_prob"]].join(d[["extrap_space_nrmse", "divergence_prob"]], rsuffix="_rd")
    counts("fig2", n_pairs=int(len(ratio)), median_rank=int(rank), n_seeds=len(F.seeds_of(lor)))
    sc = stream_check()
    if sc is not None:
        counts("fig2", streams=sc)
    return SimpleNamespace(df=df, lor=lor, u=u, d=d, ratio=ratio, rank=rank, cell=cell, regime=regime, width=int(width),
                           seed=int(seed), data=data, X=X, train_max_norm_origin=float(np.linalg.norm(X, axis=1).max()),
                           pair=pair)


def _roll2(model):
    c = ctx2()
    return np.load(os.path.join(F.run_path("factorial", f"S5__{model}__{c.regime}__h{c.width}__seed{c.seed}"),
                                "rollouts.npz"))


def p2A(ax, letter="A", lx=-0.04, ly=1.02, legend_kw=None):
    c = ctx2()
    X, data = c.X, c.data
    c0 = X.mean(0)
    dist_train = np.linalg.norm(X - c0, axis=1)
    R_data = float(dist_train.max())
    rng = np.random.default_rng(0)
    dist_shell = rng.uniform(0.5 * R_data, 3.0 * R_data, 200000)
    dist_test = np.linalg.norm(data["extrap_test"]["x0"] - c0, axis=1)
    bins = np.linspace(0, 110, 89)
    for vals, col, lab, alpha in [(dist_train, F.MUTED, "training states (labeled)", 0.35),
                                  (dist_shell, F.MC["rdf"], "shell states (unlabeled, penalty only)", 0.25)]:
        hh, _ = np.histogram(vals, bins=bins, density=True)
        ax.stairs(hh, bins, color=col, fill=True, alpha=alpha, lw=0)
        ax.stairs(hh, bins, color=col, lw=0.9, label=lab)
    ytop = ax.get_ylim()[1]
    ax.vlines(dist_test, -0.09 * ytop, -0.02 * ytop, color=F.INK, lw=0.6,
              label=f"distant test starts ({len(dist_test)})")
    ax.set_ylim(-0.1 * ytop, ytop * 1.02)
    ax.axhline(0, color=F.MUTED, lw=0.5)
    ax.axvline(R_data, color=F.MUTED, lw=0.7, ls=(0, (1, 2)))
    ax.text(R_data + 1.5, 0.62 * ytop, r"$R_{\rm data}$", fontsize=7.5, color=F.MUTED, va="top")
    ax.set_xlim(0, 110)
    F.labels(ax, title="where the penalty acts", ylabel="density",
             xlabel=r"distance from the training centroid, $\Vert x-c_0\Vert$")
    ax.set_yticks([])
    ax.legend(**(legend_kw or dict(loc="upper right", bbox_to_anchor=(1.0, 1.02), handlelength=1.4)))
    F.panel(ax, letter, x=lx, y=ly)
    NUM["fig2"]["A"] = {"centroid": c0, "R_data": R_data, "shell": [0.5 * R_data, 3 * R_data],
                        "test_dist_range": [float(dist_test.min()), float(dist_test.max())],
                        "test_norm_range": [float(np.linalg.norm(data["extrap_test"]["x0"], axis=1).min()),
                                            float(np.linalg.norm(data["extrap_test"]["x0"], axis=1).max())],
                        "train_max_norm_origin": c.train_max_norm_origin}
    counts("fig2", n_test_starts=int(len(dist_test)))


def p2B(ax, letter="B", lx=-0.04, ly=1.02):
    c = ctx2()
    zu, zr = _roll2("unc"), _roll2("rdf")
    t = zu["long_t"]
    truth = zu["lorenz_true"]
    tn = np.linalg.norm(truth[int(0.3 * len(truth)):], axis=1)
    ax.axhspan(tn.min(), tn.max(), color="#eeeeee", zorder=0)
    lab = dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.85)
    ax.text(t[-1], tn.max() * 1.15, "true attractor", fontsize=6.6, color=F.MUTED, ha="right", va="bottom", bbox=lab,
            zorder=6)
    for z, m in [(zu, "unc"), (zr, "rdf")]:
        for k_ in range(z["long_norm"].shape[0]):
            ax.plot(t, z["long_norm"][k_], color=F.MC[m], lw=0.7, alpha=0.85, label=F.LABEL[m] if k_ == 0 else None)
    ax.axhline(1e4, color=F.INK, lw=0.6, ls=(0, (3, 2)))
    ax.text(t[-1], 1.25e4, "divergence threshold", fontsize=6.6, color=F.INK, ha="right", va="bottom", bbox=lab,
            zorder=6)
    ax.set_yscale("log")
    ax.set_ylim(5, 3e5)
    ax.set_xlim(0, t[-1])
    nstart = int(zu["long_norm"].shape[0])
    F.labels(ax, title=f"{nstart} distant starts, median pair", ylabel=r"$\Vert x(t)\Vert$", xlabel="time")
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.66), handlelength=1.2, frameon=True, facecolor="white",
              edgecolor="none", framealpha=0.85)
    F.panel(ax, letter, x=lx, y=ly)
    NUM["fig2"]["B"] = {"unc_max": float(zu["long_norm"].max()), "rdf_max": float(zr["long_norm"].max()),
                        "unc_n_over_threshold": int((zu["long_norm"].max(1) > 1e4).sum()),
                        "unc_final": zu["long_norm"][:, -1], "rdf_final": zr["long_norm"][:, -1],
                        "true_norm_range": [float(tn.min()), float(tn.max())],
                        "unc_div_prob": float(c.u.loc[c.cell].divergence_prob),
                        "rdf_div_prob": float(c.d.loc[c.cell].divergence_prob)}
    counts("fig2", n_long_starts_shown=nstart)
    lc = c.lor.set_index(F.KEY)
    NUM["fig2"]["cell_amp"] = {m: float(lc[lc.model == m].loc[c.cell].amp) for m in ["unc", "rdf"]}


def p2C(ax, letter="C", lx=-0.04, ly=1.02):
    c = ctx2()
    lor = c.lor
    pos_beyond = 0
    prof = {}
    for m in ["unc", "rdf"]:
        rows = []
        for r_ in lor[lor.model == m].itertuples():
            z = np.load(os.path.join(F.run_path("factorial", r_.run), "rollouts.npz"))
            rad = z["radial_radii"]
            rows.append(z["radial_r_model"] / rad ** 2)
            ax.plot(rad, z["radial_r_model"] / rad ** 2, color=F.MC[m], lw=0.5, alpha=0.35)
            if m == "unc" and np.any(z["radial_r_model"][rad > c.train_max_norm_origin] > 0):
                pos_beyond += 1
        prof[m] = np.array(rows)
        ax.plot(rad, np.median(prof[m], axis=0), color=F.MC[m], lw=1.6)
    n = len(prof["unc"])
    true_c = -(10.0 + 1.0 + 8.0 / 3.0) / 3.0
    ax.axhline(true_c, color=F.INK, lw=1.0, ls=(0, (3, 2)))
    box = dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85)
    ax.text(11, 10.4, f"vanilla ({n} models)", fontsize=6.6, color=F.MC["unc"], va="top", bbox=box)
    ax.text(11, -3.6, "true field", fontsize=6.6, color=F.INK, bbox=box)
    ax.text(11, -29.0, f"RD data-derived ({len(prof['rdf'])} models)", fontsize=6.6, color=F.MC["rdf"], bbox=box)
    ax.axhline(0, color=F.MUTED, lw=0.6)
    ax.axvspan(0, c.train_max_norm_origin, color="#f3f3f3", zorder=0)
    ax.axvspan(45, 80, color="#ece8f7", zorder=0)
    ax.text(44, 10.4, "data", fontsize=6.6, color=F.MUTED, ha="right", va="top")
    ax.text(62.5, 10.4, "test starts", fontsize=6.6, color=F.MC["unc"], ha="center", va="top")
    ax.set_xlim(10, rad.max()); ax.set_ylim(-31, 11)
    F.labels(ax, title=f"learned radial profile, all {n} pairs", ylabel=r"$\langle x^{\top}\!f\rangle/r^{2}$",
             xlabel=r"radius about the origin, $r$")
    F.panel(ax, letter, x=lx, y=ly)
    NUM["fig2"]["C"] = {"unc_positive_beyond_data": pos_beyond, "n": int(n), "true_mean_coef": true_c,
                        "unc_median_at_far": float(np.median(prof["unc"][:, rad > 60])),
                        "rdf_median_at_far": float(np.median(prof["rdf"][:, rad > 60]))}


def p2D(ax, letter="D", lx=-0.32, ly=1.02):
    pair = ctx2().pair
    for _, r_ in pair.iterrows():
        ax.plot([0, 1], [r_.extrap_space_nrmse, r_.extrap_space_nrmse_rd], color=F.FAINT, lw=0.5, zorder=1)
    rng = np.random.default_rng(1)
    ax.scatter(np.zeros(len(pair)) + rng.uniform(-0.04, 0.04, len(pair)), pair.extrap_space_nrmse, s=7,
               color=F.MC["unc"], zorder=2, lw=0)
    ax.scatter(np.ones(len(pair)) + rng.uniform(-0.04, 0.04, len(pair)), pair.extrap_space_nrmse_rd, s=7,
               color=F.MC["rdf"], zorder=2, lw=0)
    ax.set_yscale("log")
    ax.set_xticks([0, 1], ["vanilla", "RD data-\nderived"])
    ax.set_xlim(-0.35, 1.35)
    ax.grid(axis="x", visible=False)
    F.labels(ax, title="spatial extrapolation", ylabel="NRMSE")
    F.panel(ax, letter, x=lx, y=ly)
    rs = F.summary(pair.extrap_space_nrmse_rd / pair.extrap_space_nrmse)
    NUM["fig2"]["D"] = {"ratio": rs, "unc_nrmse_median": float(pair.extrap_space_nrmse.median()),
                        "rdf_nrmse_median": float(pair.extrap_space_nrmse_rd.median()),
                        "unc_div_median": float(pair.divergence_prob.median()),
                        "unc_div_max": float(pair.divergence_prob.max()),
                        "unc_div_nonzero": int((pair.divergence_prob > 0).sum()),
                        "rdf_div_max": float(pair.divergence_prob_rd.max())}
    counts("fig2", rdf_div_nonzero=int((pair.divergence_prob_rd > 0).sum()))


def p2E(ax, letter="E", lx=-0.36, ly=1.02):
    pair = ctx2().pair
    rng = np.random.default_rng(1)            # v13 drew the jitter of D first from the same generator
    rng.uniform(-0.04, 0.04, len(pair)); rng.uniform(-0.04, 0.04, len(pair))
    for j_, (col, mcol) in enumerate([("divergence_prob", "unc"), ("divergence_prob_rd", "rdf")]):
        F.strip(ax, pair[col].values, j_, F.MC[mcol], rng, width=0.3, s=7, alpha=0.6, bar=0.22)
    ax.set_xticks([0, 1], ["vanilla", "RD data-\nderived"])
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(-0.03, max(0.85, 1.06 * float(np.nanmax(pair[["divergence_prob", "divergence_prob_rd"]].values))))
    ax.grid(axis="x", visible=False)
    F.labels(ax, title="divergence", ylabel="fraction of rollouts")
    F.panel(ax, letter, x=lx, y=ly)


# ================================================================= Fig. 3 (the design ladder)
X0_3 = {"S2": np.zeros(2), "S3": np.zeros(2), "S5": np.array([0.0, 0.0, 38.0]), "S7": np.zeros(64)}


@functools.lru_cache(None)
def ctx3():
    df = F.factorial()
    cfg = yaml.safe_load(open(F.FACT_CONFIG))
    rstar = {"S3": np.sqrt(0.5), "S5": 8.0 / 3.0 * 38.0, "S7": bound_radius(oracle_constants("S7"))}   # 21.911..., the value of the paper to 1e-15
    sp = F.paired(df, "extrap_space_nrmse", F.LADDER)
    ip = F.paired(df, "interp_nrmse", F.LADDER)
    counts("fig3", n_pairs=npairs(sp, "S5", "rdf"), n_seeds=len(F.seeds_of(df)))
    NUM["fig3"].setdefault("C", {})          # v13 wrote an empty "C" key; kept so the files match key for key
    return SimpleNamespace(df=df, cfg=cfg, rstar=rstar, sp=sp, ip=ip, n=npairs(sp, "S5", "rdf"))


def p3A(ax, letter="A", lx=-0.07, ly=1.04, legend_kw=None):
    c = ctx3()
    NUM["fig3"].setdefault("A", {})
    rng = np.random.default_rng(0)
    items = [("data", "training states", F.MUTED), ("sh", "analytic shells", F.MC["rdo_sh"]),
             ("df", "data-derived shell", F.MC["rdf"]), ("te", "distant test starts", F.INK)]
    yrow = {s: i for i, s in enumerate(["S7", "S5", "S3", "S2"])}
    for s in F.SYSTEMS:
        sysm = get_system(s)
        meta = sysm.meta
        data = generate_data(sysm, c.cfg.get("data", {}), seed=0)
        Xtr = data["train"]["X"].reshape(-1, sysm.n)
        x0 = X0_3[s]
        c0 = Xtr.mean(0)
        R_data = float(np.linalg.norm(Xtr - c0, axis=1).max())
        rngs = {"data": np.linalg.norm(Xtr - x0, axis=1)}
        if s in c.rstar:
            lo, hi = 0.3 * meta["R_op"], max(meta["R_far_hi"], 2 * c.rstar[s])
            rngs["sh"] = np.array([lo, hi])
        U = rng.standard_normal((20000, sysm.n)); U /= np.linalg.norm(U, axis=1, keepdims=True)
        rngs["df"] = np.linalg.norm(c0 + U * rng.uniform(0.5 * R_data, 3 * R_data, (20000, 1)) - x0, axis=1)
        rngs["te"] = np.linalg.norm(data["extrap_test"]["x0"] - x0, axis=1)
        base = yrow[s]
        for k_, (key, lab, col) in enumerate(items):
            if key not in rngs:
                continue
            v = rngs[key]
            a, b = float(np.min(v)), float(np.max(v))
            yy = base + 0.32 - 0.16 * k_
            ax.plot([max(a, 0.12), b], [yy, yy], color=col, lw=3.2, solid_capstyle="butt", alpha=0.9,
                    label=lab if s == "S3" else None)
        if s in c.rstar:
            ax.plot([c.rstar[s]] * 2, [base - 0.28, base + 0.42], color=F.INK, lw=1.1)
            ax.text(c.rstar[s] * 1.05, base + 0.42, r"$R^*$", fontsize=7, color=F.INK, va="center")
        NUM["fig3"]["A"][s] = {"x_star": x0[:3].tolist(), "R_star": c.rstar.get(s), "R_data": R_data,
                               **{k: [float(np.min(v)), float(np.max(v))] for k, v in rngs.items()}}
    ax.set_xscale("log")
    ax.set_xlim(0.12, 400)
    ax.set_ylim(-0.55, 3.65)
    ax.set_yticks([yrow[s] for s in ["S7", "S5", "S3", "S2"]], ["random\nnetwork", "Lorenz", "Hopf", "Van der Pol"])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    F.labels(ax, title="where each variant evaluates the penalty",
             xlabel=r"distance from the analytic center $x^*$ (log scale)")
    # inside the empty upper right (beyond the Van der Pol and Hopf ranges), so it belongs to this panel
    ax.legend(**(legend_kw or dict(loc="upper right", ncol=2, fontsize=6.2, handlelength=1.4, columnspacing=1.0,
                                   borderaxespad=0.3, labelspacing=0.3)))
    F.panel(ax, letter, x=lx, y=ly)


LIM3 = {"S2": ((0.4, 4), (0.4, 1.5)), "S3": ((0.4, 30), (0.15, 2.5)), "S5": ((0.2, 3), (3e-4, 0.3)),
        "S7": ((0.4, 40), (0.2, 2.5))}


def p3BE(axes, letters, header=True):
    """The ladder as a cost-benefit path, one axes per system (v13 3B to 3E); shared legend above the row."""
    c = ctx3()
    NUM["fig3"].setdefault("B", {})
    for j_, s_ in enumerate(F.SYSTEMS):
        ax = axes[j_]
        (x0_, x1_), (y0_, y1_) = LIM3[s_]
        ax.add_patch(Rectangle((x0_, y0_), 1 - x0_, 1 - y0_, fc="#eef3ee", ec="none", zorder=0))
        ax.axvline(1, color=F.MC["unc"], lw=0.8, zorder=1); ax.axhline(1, color=F.MC["unc"], lw=0.8, zorder=1)
        NUM["fig3"]["B"][s_] = {}
        for m in F.LADDER:
            a_ = c.sp[(c.sp.system == s_) & (c.sp.model == m)].ratio.values
            b_ = c.ip[(c.ip.system == s_) & (c.ip.model == m)].ratio.values
            if len(a_) == 0:
                continue
            xm, ym = np.median(b_), np.median(a_)
            ax.scatter([xm], [ym], s=26, color=F.MC[m], edgecolor="white", lw=0.6, zorder=4)
            iqr_cross(ax, xm, ym, np.quantile(b_, [0.25, 0.75]), np.quantile(a_, [0.25, 0.75]), F.MC[m])
            NUM["fig3"]["B"][s_][m] = {"spatial": F.summary(a_), "interp": F.summary(b_)}
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(x0_, x1_); ax.set_ylim(y0_, y1_)
        xt = [t for t in [0.3, 1, 3, 10, 30] if x0_ <= t <= x1_]
        yt = [t for t in [0.001, 0.01, 0.1, 0.3, 1, 2] if y0_ <= t <= y1_]
        ax.minorticks_off()
        ax.set_xticks(xt, [f"{t:g}" for t in xt]); ax.set_yticks(yt, [f"{t:g}" for t in yt])
        ax.text(x0_ * 1.06, y0_ * 1.1, "better\non both", fontsize=5.5, color="#5f7f5f", va="bottom")
        F.labels(ax, title=F.SYS[s_], ylabel="spatial extrapolation" if j_ == 0 else None, xlabel="interpolation")
        if s_ == "S2":
            ax.text(x1_ * 0.92, y0_ * 1.1, "only RD data-derived\n(no certificate)", fontsize=5.8,
                    color=F.MUTED, ha="right", va="bottom")
        if j_ == 0:
            F.panel(ax, letters[0], x=-0.3, y=1.02)
            if header:
                ax.text(-0.3, 1.2, f"ratio to vanilla (median and interquartile range of {c.n} pairs)",
                        transform=ax.transAxes, fontsize=7.0, ha="left", va="bottom", color=F.INK)
        else:
            F.panel(ax, letters[j_], x=-0.2, y=1.02)
    handles = [plt.Line2D([], [], color=F.MC[m], marker="o", lw=0, ms=4.5, label=F.LABEL[m]) for m in F.LADDER]
    header_legend(axes, 1.2, handles, ncol=2, fontsize=6.1)


def p3F(ax, letter="F", lx=-0.24, ly=1.15):
    c = ctx3()
    cols, M, txt, mask = [], [], [], []
    for s_ in F.SYSTEMS:
        for met, nm in [("extrap_space_nrmse", "spatial"), ("interp_nrmse", "interp.")]:
            cols.append(f"{F.SYS[s_] if s_ != 'S7' else 'rand. net.'}\n{nm}")
    rows = [F.LABEL[m] for m in F.LADDER]
    half = c.n / 2
    for m in F.LADDER:
        row, trow, mrow = [], [], []
        for s_ in F.SYSTEMS:
            for tab in (c.sp, c.ip):
                v = tab[(tab.system == s_) & (tab.model == m)].ratio.values
                if len(v) == 0:
                    row.append(half); trow.append(""); mrow.append(True)
                    continue
                k = int(np.sum(v < 1)); ident = int(np.sum(np.abs(v - 1) < 1e-12))
                same = ident == len(v)
                row.append(half if same else k); trow.append("same as\nvanilla" if same else f"{k}"); mrow.append(False)
        M.append(row); txt.append(trow); mask.append(mrow)
    M = np.array(M, float)
    F.table(ax, M, rows, cols, cmap="RdBu", norm=TwoSlopeNorm(vcenter=half, vmin=0, vmax=c.n), text=txt,
            row_colors=[F.MC[m] for m in F.LADDER], mask=np.array(mask), fontsize=6.4)
    for tl in ax.get_xticklabels():
        tl.set_fontsize(6.0)
    for tl in ax.get_yticklabels():
        tl.set_fontsize(6.3)
    for k_ in range(1, 4):
        ax.axvline(2 * k_ - 0.5, color="white", lw=3)
    ax.xaxis.tick_top()
    ax.set_title(f"pairs better than vanilla, of {c.n} (red: most pairs worse; blue: most pairs better)",
                 fontsize=7.0, pad=18)
    F.panel(ax, letter, x=lx, y=ly)
    NUM["fig3"]["F"] = {"matrix": M.tolist(), "rows": F.LADDER, "cols": cols}
    a = c.sp[(c.sp.system == "S7") & (c.sp.model == "rdo")].set_index(F.KEY).ratio
    b = c.ip[(c.ip.system == "S7") & (c.ip.model == "rdo")].set_index(F.KEY).ratio.reindex(a.index)
    counts("fig3", rdo_S7_identical=int(np.sum((np.abs(a - 1) < 1e-12) & (np.abs(b - 1) < 1e-12))))


# ================================================================= Fig. 4 (diagnostics)
SHOWN4 = ["unc", "rdo", "rdo_sh", "rdo_shn", "rdf", "l1", "l3a", "l3b"]


def p4A(ax, letter="A", lx=-0.14, band_in=0.42):
    """band_in: height (inches) of the band between the title and the axes that holds the model legend; the layout
    lowers this axes' top by band_in, so the title stays level with the next panel's title."""
    df = F.factorial()
    lor = df[df.system == "S5"].copy()
    rng = np.random.default_rng(1)
    other = lor[~lor.model.isin(SHOWN4)]
    ax.scatter(other.radial_neg_frac_far, other.divergence_prob + rng.uniform(-0.006, 0.006, len(other)), s=5,
               color=F.FAINT, lw=0, alpha=0.7, label="other losses")
    for m in SHOWN4:
        d_ = lor[lor.model == m]
        ax.scatter(d_.radial_neg_frac_far, d_.divergence_prob + rng.uniform(-0.006, 0.006, len(d_)), s=6,
                   color=F.MC[m], lw=0, alpha=0.8, label=F.LABEL[m])
    r_p = pearsonr(lor.radial_neg_frac_far, lor.divergence_prob)
    rng_t = np.random.default_rng(0)
    Ut = rng_t.standard_normal((200000, 3)); Ut /= np.linalg.norm(Ut, axis=1, keepdims=True)
    Xt = Ut * rng_t.uniform(45, 80, (200000, 1))
    true_in = float(np.mean(np.sum(Xt * T.f_lorenz(T._t(Xt)).numpy(), axis=1) <= 0))
    ax.axvline(true_in, color=F.INK, lw=0.8, ls=(0, (3, 2)))
    ytop = max(0.85, 1.06 * float(lor.divergence_prob.max()))       # v13: 0.85; grows with the data
    ax.text(true_in - 0.015, ytop - 0.02, "true field", fontsize=6.4, color=F.INK, ha="right", va="top")
    ax.set_xlim(0.2, 1.03); ax.set_ylim(-0.03, ytop)
    ax.text(0.98, 0.6, f"Pearson\n$r={r_p[0]:.2f}$", transform=ax.transAxes, ha="right", fontsize=6.6, color=F.INK)
    F.labels(ax, title=None, ylabel="divergence fraction", xlabel="far-field inward fraction")
    ax.set_title(f"Lorenz, {len(lor)} runs", pad=72 * band_in + 3.0)
    F.panel(ax, letter, x=lx, y=1.0 + (band_in + 0.03) / ax_inches(ax)[1])
    NUM["fig4"]["A"] = {"pearson": float(r_p[0]), "n": int(len(lor)), "true_inward_fraction": true_in,
                        "unc_inward": [float(lor[lor.model == "unc"].radial_neg_frac_far.min()),
                                       float(lor[lor.model == "unc"].radial_neg_frac_far.max())],
                        "unc_div_max": float(lor[lor.model == "unc"].divergence_prob.max()),
                        "means": {m: [float(lor[lor.model == m].radial_neg_frac_far.mean()),
                                      float(lor[lor.model == m].divergence_prob.mean())] for m in SHOWN4}}
    counts("fig4", n_losses=int(lor.model.nunique()), n_pairs=int((lor.model == "unc").sum()),
           other_losses=sorted(other.model.unique().tolist()),
           div_runs={m: int((lor[lor.model == m].divergence_prob > 0).sum()) for m in SHOWN4},
           runs_per_model={m: int((lor.model == m).sum()) for m in SHOWN4})
    handles, labels_ = ax.get_legend_handles_labels()
    ax.legend(handles[1:] + handles[:1], labels_[1:] + labels_[:1], loc="lower left", bbox_to_anchor=anchor(ax, -0.04, 0.03),
              ncol=3, handletextpad=0.1, columnspacing=0.7, markerscale=1.4, fontsize=5.6, labelspacing=0.25,
              borderaxespad=0.0, borderpad=0.0)


def p4B(ax, letter="B", lx=-0.14, ly=1.03):
    df = F.factorial()
    u = df[df.model == "unc"].set_index(F.KEY)
    d = df[df.model == "rdf"].set_index(F.KEY)
    ratio = d.extrap_space_nrmse / u.extrap_space_nrmse.reindex(d.index)
    xin = u.radial_neg_frac_far.reindex(d.index)
    NUM["fig4"]["B"] = {"within": {}}
    lab_pos = {"S2": (0.645, 1.9), "S3": (0.9, 1.9), "S5": (0.47, 3e-2), "S7": (0.55, 0.16)}
    for s in F.SYSTEMS:
        m_ = ratio.index.get_level_values(0) == s
        xs, ys = xin[m_].values, ratio[m_].values
        ax.scatter(xs, ys, s=7, color=F.SC[s], marker=F.SMARK[s], lw=0, alpha=0.3, zorder=1)
        xm, ym = np.median(xs), np.median(ys)
        ax.plot(np.quantile(xs, [0.25, 0.75]), [ym, ym], color=F.SC[s], lw=1.6, zorder=3)
        ax.plot([xm, xm], np.quantile(ys, [0.25, 0.75]), color=F.SC[s], lw=1.6, zorder=3)
        ax.scatter([xm], [ym], s=40, color=F.SC[s], marker=F.SMARK[s], edgecolor="white", lw=0.7, zorder=4,
                   label=F.SYS[s])
        rho_s = spearmanr(xs, ys)
        k_, b_ = np.polyfit(xs, np.log10(ys), 1)
        ax.text(*lab_pos[s], f"within: $\\rho={rho_s[0]:+.2f}$", fontsize=6.0, color=F.SC[s], ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85), zorder=6)
        NUM["fig4"]["B"]["within"][s] = {"rho": float(rho_s[0]), "p": float(rho_s[1]), "slope_log10_per_unit": float(k_),
                                         "inward": [float(xs.min()), float(xs.max())], "median_ratio": float(ym),
                                         "median_inward": float(xm)}
    rho = spearmanr(xin, ratio)
    NUM["fig4"]["B"].update({"rho": float(rho[0]), "p": float(rho[1]), "n": int(len(ratio))})
    ax.axhline(1, color=F.MC["unc"], lw=0.8)
    ax.set_yscale("log"); ax.set_ylim(4e-5, 4)
    ax.set_xlim(0.2, 1.03)
    F.labels(ax, title=f"does vanilla's far field predict the gain? (all {len(ratio)} pairs: $\\rho={rho[0]:.2f}$)",
             ylabel="RD data-derived / vanilla", xlabel="vanilla far-field inward fraction")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.08), handletextpad=0.2, borderaxespad=0.1, fontsize=6.2)
    F.panel(ax, letter, x=lx, y=ly)


ORDER4C_LAB = {"S1": "spiral", "S2": "Van der Pol", "S3": "Hopf", "S4": "double well", "S5": "Lorenz (origin)",
               "S7": "random network"}


def p4CD(axc, axd, letters, lxc=-0.47, lyc=1.06, lxd=-0.03, lyd=1.06, title_c=None, title_d=None, legend=True):
    """True far-field profile (lollipop, v13 4C) and the inward-term ablation (dumbbell, v13 4D); axd shares y.

    title_c / title_d override the titles (title_d may contain {n}, the runs per system); legend=False drops the
    marker key, for layouts where title_d states it."""
    c1 = F.load_campaign("ablation6")
    k = ["system", "width", "seed"]
    full = c1[c1.model == "sabl_all"].set_index(k)["extrap_space_nrmse"]
    noin = c1[c1.model == "sabl_no_inward"].set_index(k)["extrap_space_nrmse"].reindex(full.index)
    hr = {}
    for s, key in [("S1", "S1"), ("S2", "S2"), ("S3", "S3"), ("S4", "S4"), ("S5", "S5_origin"), ("S7", "S7")]:
        hr[s] = float(profile(key, [100.0], k=512, steps=250)[0] / 100.0 ** 2)
    order = sorted(hr, key=lambda s: hr[s])
    yy = np.arange(len(order))
    for i, s in enumerate(order):
        axc.plot([0, hr[s]], [i, i], color=F.SC[s], lw=1.4)
        axc.scatter([hr[s]], [i], s=28, color=F.SC[s], marker=F.SMARK[s], zorder=3, lw=0)
    axc.axvline(0, color=F.MUTED, lw=0.8)
    axc.set_xscale("symlog", linthresh=0.1, linscale=0.5)
    axc.set_xlim(-3e4, 60)
    axc.set_xticks([-1e4, -1, 0, 1, 10], [r"$-10^4$", r"$-1$", "0", "1", "10"])
    axc.minorticks_off()
    axc.set_yticks(yy, [ORDER4C_LAB[s] for s in order])
    for tl, s in zip(axc.get_yticklabels(), order):
        tl.set_color(F.SC[s])
    axc.set_ylim(len(order) - 0.5, -0.5)
    axc.grid(axis="y", visible=False)
    F.labels(axc, title=title_c or "true field far away (< 0: inward)", xlabel=r"$h(100)/100^2$")
    F.panel(axc, letters[0], x=lxc, y=lyc)
    NUM["fig4"]["C"] = {}
    nrun = None
    for i, s in enumerate(order):
        a_ = full[full.index.get_level_values(0) == s].values
        b_ = noin[noin.index.get_level_values(0) == s].values
        ma, mb = float(np.mean(a_)), float(np.mean(b_))
        hurt = mb > ma
        axd.plot([ma, mb], [i, i], color="#b4b4b4", lw=2.6, solid_capstyle="round", zorder=1)
        axd.scatter([ma], [i], s=34, color=F.SC[s], marker="o", zorder=3, lw=0)
        axd.scatter([mb], [i], s=34, facecolor="white", edgecolor=F.SC[s], marker="o", zorder=3, lw=1.2)
        delta = b_ - a_
        n_hurt = int(np.sum(delta > 0))
        nrun = len(delta)
        axd.text(max(ma, mb) + 0.06, i, f"{np.mean(delta):+.2f}  ({n_hurt} of {len(delta)} worse)", va="center",
                 fontsize=6.2, color=F.INK if hurt else "#2f6e3b")
        NUM["fig4"]["C"][s] = {"h_over_r2_at_100": hr[s], "mean_all": ma, "mean_no_inward": mb,
                               "mean_delta": float(np.mean(delta)), "n": int(len(delta)),
                               "n_negative": int(np.sum(delta < 0)), "n_worse": n_hurt}
    axd.axhline(3.5, color=F.MUTED, lw=0.6, ls=(0, (1, 2)))
    axd.set_xlim(0.55, 4.6)
    axd.tick_params(axis="y", labelleft=False, length=0)
    axd.grid(axis="y", visible=False)
    if legend:
        axd.scatter([], [], s=30, color=F.MUTED, label="all six terms")
        axd.scatter([], [], s=30, facecolor="white", edgecolor=F.MUTED, lw=1.2, label="without the inward term")
        axd.legend(loc="lower right", fontsize=6.2, handletextpad=0.2, borderaxespad=0.1)
    title_d = title_d or "effect of removing the inward term (six-term penalty, mean of {n} runs)"
    F.labels(axd, title=title_d.format(n=nrun), xlabel="spatial-extrapolation NRMSE")
    F.panel(axd, letters[1], x=lxd, y=lyd)
    counts("fig4", ablation_runs_per_system=int(nrun), ablation_seeds=len(F.seeds_of(c1)),
           ablation_widths=sorted(int(w) for w in c1.width.unique()))


# ================================================================= Fig. 5 (the learned vector field)
@functools.lru_cache(None)
def cell5():
    """Hopf median pair by the RD + shell / vanilla in-data field-error ratio (v13: ms_cleanT, width 256, seed 1)."""
    df = F.factorial()
    h = df[df.system == "S3"]
    u = h[h.model == "unc"].set_index(F.KEY).field_err_interp
    r = (h[h.model == "rdo_sh"].set_index(F.KEY).field_err_interp / u.reindex(h[h.model == "rdo_sh"].set_index(F.KEY).index))
    r = r.sort_values()
    k = r.index[len(r) // 2]
    counts("fig5", hopf_cell_rank=int(len(r) // 2), hopf_cell_n=int(len(r)),
           hopf_cell=[k[1], int(k[2]), int(k[3])])
    return (k[1], int(k[2]), int(k[3]))


MODELS5 = F.LADDER + ["l1", "l3a"]
LIM5 = {"S2": ((0.5, 3), (0.5, 2)), "S3": ((0.4, 30), (0.4, 3)), "S5": ((0.3, 20), (0.4, 2)), "S7": ((0.4, 60), (0.4, 3))}


def p5A(axes, cax, letter="A", lx=-0.02, ly=1.04):
    """Four field maps (truth, vanilla, RD + shell, RD data-derived) and the colorbar axes (v13 5A)."""
    CELL = cell5()
    NUM["fig5"].setdefault("A", {})
    norm = LogNorm(1e-2, 1.0)
    cmap = plt.get_cmap("YlOrRd")
    titles = [("truth", None), ("vanilla", "unc"), ("RD + shell", "rdo_sh"), ("RD data-derived", "rdf")]
    im = None
    for j, (title, m) in enumerate(titles):
        ax = axes[j]
        run = f"S3__{m or 'unc'}__{CELL[0]}__h{CELL[1]}__seed{CELL[2]}"
        z = np.load(os.path.join(F.DATA, f"field_{run}.npz"))
        chk = json.load(open(os.path.join(F.DATA, f"field_{run}.check.json")))
        g = z["grid"]
        GX, GY = np.meshgrid(g, g)
        fld = z["f_true"] if m is None else z["f_model"]
        if m is not None:
            err = np.linalg.norm(z["f_model"] - z["f_true"], axis=2)
            rel = err / np.maximum(np.linalg.norm(z["f_true"], axis=2), 1e-9)
            im = ax.imshow(np.clip(rel, 1e-2, 1.0), origin="lower", extent=[g[0], g[-1], g[0], g[-1]], cmap=cmap,
                           norm=norm, interpolation="bilinear", zorder=0)
            inside = np.hypot(GX, GY) <= 1.4
            NUM["fig5"]["A"][m] = {"rms_err_in_disk": float(np.sqrt(np.mean(err[inside] ** 2))),
                                   "identical_rerun": chk["identical"],
                                   "median_rel_err_in_disk": float(np.median(rel[inside])),
                                   "median_rel_err_outside": float(np.median(rel[~inside]))}
        else:
            ax.set_facecolor("white")
        ax.streamplot(GX, GY, fld[..., 0], fld[..., 1], color=F.INK if m is not None else F.MUTED, density=1.05,
                      linewidth=0.45, arrowsize=0.45, zorder=2)
        ax.add_patch(Circle((0, 0), 1.4, fc="none", ec=F.INK, lw=0.9, ls=(0, (3, 2)), zorder=3))
        ax.add_patch(Circle((0, 0), np.sqrt(0.5), fc="none", ec=F.SC["S3"], lw=1.0, zorder=3))
        ax.set_xlim(g[0], g[-1]); ax.set_ylim(g[0], g[-1]); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        ax.set_title(title, fontsize=7.2, color=F.MC[m] if m else F.INK, loc="left")
        if j == 0:
            F.panel(ax, letter, x=lx, y=ly)
            NUM["fig5"]["A"]["cell"] = list(CELL)
    cb = ax.figure.colorbar(im, cax=cax)
    cb.ax.tick_params(labelsize=6)
    cax.text(0.0, 1.03, r"$\Vert f-F\Vert\,/\,\Vert F\Vert$", transform=cax.transAxes, fontsize=6.8, ha="left",
             va="bottom")
    circles = [Line2D([], [], color=F.INK, lw=0.9, ls=(0, (3, 2))), Line2D([], [], color=F.SC["S3"], lw=1.0)]
    axes[0].legend(circles, ["region of the training initial states (radius 1.4)", "true limit cycle"],
                   loc="upper left", bbox_to_anchor=(0.0, -0.035), ncol=2, fontsize=6.2, handlelength=2.2,
                   columnspacing=1.4, borderaxespad=0.0, borderpad=0.0)


def p5BE(axes, letters, header=True):
    """Reconstruction map, one axes per system (v13 5B to 5E); shared legend above the row."""
    df = F.factorial()
    pin = F.paired(df, "field_err_interp", MODELS5)
    pfar = F.paired(df, "field_err_far", MODELS5)
    n = npairs(pin, "S5", "rdf")
    NUM["fig5"].setdefault("map", {})
    for j_, s_ in enumerate(F.SYSTEMS):
        ax = axes[j_]
        (x0_, x1_), (y0_, y1_) = LIM5[s_]
        ax.add_patch(Rectangle((x0_, y0_), 1 - x0_, 1 - y0_, fc="#eef3ee", ec="none", zorder=0))
        ax.axvline(1, color=F.MC["unc"], lw=0.8, zorder=1); ax.axhline(1, color=F.MC["unc"], lw=0.8, zorder=1)
        NUM["fig5"]["map"][s_] = {}
        for m in MODELS5:
            a_ = pin[(pin.system == s_) & (pin.model == m)].ratio.values
            b_ = pfar[(pfar.system == s_) & (pfar.model == m)].ratio.values
            if len(a_) == 0:
                continue
            xm, ym = np.median(a_), np.median(b_)
            cx, cy = min(xm, x1_ * 0.97), min(ym, y1_ * 0.97)
            ax.scatter([cx], [cy], s=26, color=F.MC[m], edgecolor="white", lw=0.6,
                       zorder=4, marker="o" if m in F.LADDER else ("s" if m == "l1" else "D"))
            iqr_cross(ax, cx, cy, np.quantile(a_, [0.25, 0.75]), np.quantile(b_, [0.25, 0.75]), F.MC[m])
            NUM["fig5"]["map"][s_][m] = {"inside": F.summary(a_), "far": F.summary(b_)}
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(x0_, x1_); ax.set_ylim(y0_, y1_)
        xt = [t for t in [0.3, 1, 3, 10, 30] if x0_ <= t <= x1_]
        yt = [t for t in [0.5, 1, 2] if y0_ <= t <= y1_]
        ax.minorticks_off()
        ax.set_xticks(xt, [f"{t:g}" for t in xt]); ax.set_yticks(yt, [f"{t:g}" for t in yt])
        ax.text(x0_ * 1.05, y0_ * 1.05, "better\non both", fontsize=5.5, color="#5f7f5f", va="bottom")
        F.labels(ax, title=F.SYS[s_], ylabel="far from the data" if j_ == 0 else None, xlabel="inside the data")
        if j_ == 0:
            F.panel(ax, letters[0], x=-0.36, y=1.02)
            if header:
                ax.text(-0.36, 1.2, f"field error, ratio to vanilla (median and interquartile range of {n} pairs)",
                        transform=ax.transAxes, fontsize=7.0, ha="left", va="bottom", color=F.INK)
        else:
            F.panel(ax, letters[j_], x=-0.2, y=1.02)
    handles = [plt.Line2D([], [], color=F.MC[m], marker="o" if m in F.LADDER else ("s" if m == "l1" else "D"), lw=0,
                          ms=4.5, label=F.LABEL[m]) for m in MODELS5]
    header_legend(axes, 1.2, handles, ncol=3, fontsize=5.8)
    counts("fig5", n_pairs=n)


def p5F(ax, letter="F", lx=-0.33, ly=1.25):
    df = F.factorial()
    NUM["fig5"].setdefault("table", {})
    rows_m = ["l1", "lcol", "rdf"]
    row_lab = ["plain inward hinge (weight 1)", "weak inward-growth penalty (weight 0.01)", "RD data-derived"]
    cols, M = [], []
    for s_ in F.SYSTEMS:
        for nm in ["spatial", "interp."]:
            cols.append(f"{F.SYS[s_] if s_ != 'S7' else 'rand. net.'}\n{nm}")
    sp = F.paired(df, "extrap_space_nrmse", rows_m)
    ip = F.paired(df, "interp_nrmse", rows_m)
    for m in rows_m:
        row = []
        NUM["fig5"]["table"][m] = {}
        for s_ in F.SYSTEMS:
            for tab, nm in [(sp, "spatial"), (ip, "interp")]:
                v = tab[(tab.system == s_) & (tab.model == m)].ratio.values
                row.append(float(np.median(v)))
                NUM["fig5"]["table"][m][f"{s_}_{nm}"] = F.summary(v)
        M.append(row)
    M = np.array(M)
    txt = [[(f"{v:.3f}" if v < 0.01 else f"{v:.2f}") for v in r] for r in M]
    F.table(ax, M, row_lab, cols, cmap="RdBu_r", norm=LogNorm(0.1, 10), text=txt, fontsize=6.4,
            row_colors=[F.MC[m] for m in rows_m])
    for tl in ax.get_xticklabels():
        tl.set_fontsize(6.0)
    for k_ in range(1, 4):
        ax.axvline(2 * k_ - 0.5, color="white", lw=3)
    ax.xaxis.tick_top()
    ax.set_title(f"ratio to vanilla, median of {npairs(sp, 'S5', 'rdf')} pairs (blue: better; red: worse)",
                 fontsize=7.0, pad=18)
    F.panel(ax, letter, x=lx, y=ly)


# ================================================================= Fig. 6 (dynamics)
def p6A(axes, letter="A", lx=-0.14, ly=1.06):
    df = F.factorial()
    cell = cell5()                       # the same cell as the field maps
    NUM["fig6"]["A"] = {"cell": list(cell)}
    for i, m in enumerate(["unc", "rdf", "rdo_sh"]):
        ax = axes[i]
        z = np.load(os.path.join(F.run_path("factorial", f"S3__{m}__{cell[0]}__h{cell[1]}__seed{cell[2]}"), "rollouts.npz"))
        t, tr, pr = z["t_ext"], z["traj_true_ov"][0, :, 0], z["traj_pred_ov"][0, :, 0]
        keep = t <= 30
        ax.plot(t[keep], tr[keep], color=F.INK, lw=0.8, ls=(0, (3, 2)))
        ax.plot(t[keep], pr[keep], color=F.MC[m], lw=1.1)
        ax.set_ylim(-1.0, 1.75); ax.set_yticks([-0.7, 0, 0.7], ["−0.7", "0", "0.7"])
        ax.set_xlim(0, 30)
        ax.grid(axis="x", visible=False)
        amp = float(df[(df.system == "S3") & (df.model == m) & (df.regime == cell[0]) &
                       (df.width == cell[1]) & (df.seed == cell[2])].amp.iloc[0])
        state = "frozen" if amp < F.FROZEN else "oscillates"
        ax.text(0.4, 1.38, F.LABEL[m] + ": " + state, ha="left", va="center", fontsize=6.6, color=F.MC[m])
        ax.set_ylabel(r"$x_1$")
        if i < 2:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("time")
        if i == 0:
            ax.set_title("Hopf, one test trajectory (dashed: truth)")
            F.panel(ax, letter, x=lx, y=ly)
        NUM["fig6"]["A"][m] = {"amp": amp}


MODELS6 = ["unc", "rdo", "rdo_sh", "rdo_shn", "rdf", "l1", "l3a", "l3b"]


def p6B(ax, letter="B", lx=-0.4, ly=1.12, wrap_title=False, two_line_cols=False):
    df = F.factorial()
    cmap = plt.get_cmap("Greys")
    NUM["fig6"]["B"] = {}
    nmax = 0
    for i, m in enumerate(MODELS6):
        NUM["fig6"]["B"][m] = {}
        for j, s in enumerate(F.SYSTEMS):
            v = df[(df.system == s) & (df.model == m)].amp.values
            if len(v) == 0:
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fc="white", ec="#dddddd", hatch="////", lw=0.4))
                ax.text(j, i, "n/a", ha="center", va="center", fontsize=6.4, color=F.MUTED)
                continue
            fz = int(np.sum(v < F.FROZEN))
            nan = int(np.sum(np.isnan(v)))
            frac = fz / len(v)
            nmax = max(nmax, len(v))
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fc=cmap(0.08 + 0.8 * frac), ec="white", lw=1.2))
            txt = f"{fz}" + (f" (+{nan} div.)" if nan else "")
            ax.text(j, i, txt, ha="center", va="center", fontsize=6.8 if not nan else 6.0,
                    color="white" if frac > 0.45 else F.INK)
            NUM["fig6"]["B"][m][s] = {"frozen": fz, "nonfinite": nan, "n": int(len(v))}
    ax.set_xlim(-0.5, 3.5); ax.set_ylim(len(MODELS6) - 0.5, -0.5)
    cols = [F.SYS[s] for s in F.SYSTEMS]
    if two_line_cols:
        cols = [c.replace("Van der Pol", "Van der\nPol").replace("random network", "random\nnetwork") for c in cols]
    ax.set_xticks(range(4), cols, fontsize=6.6)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(MODELS6)), [F.LABEL[m] for m in MODELS6], fontsize=6.6)
    for tl, m in zip(ax.get_yticklabels(), MODELS6):
        tl.set_color(F.MC[m])
    ax.tick_params(length=0)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    sep = "\n" if wrap_title else " "
    ax.set_title(f"frozen runs, of {nmax}{sep}(amplitude below 10% of the truth)", pad=16 if not two_line_cols else 22)
    F.panel(ax, letter, x=lx, y=ly)
    counts("fig6", n_runs_per_cell=int(nmax))


W1_CAP = 1e4     # a long-run distance above this (or not finite) means the long rollout diverged


def p6C(axes, letter="C", lx=-0.36, ly=1.04, header=True):
    df = F.factorial()
    NUM["fig6"]["C"] = {}
    for j, s in enumerate(["S5", "S7"]):
        ax = axes[j]
        w = df[(df.system == s) & df.model.isin(["unc", "rdf"])].pivot_table(
            index=["regime", "width", "seed"], columns="model", values="lorenz_wasserstein_mean")
        vu, vr = w["unc"].values, w["rdf"].values
        ok_u, ok_r = np.isfinite(vu) & (vu <= W1_CAP), np.isfinite(vr) & (vr <= W1_CAP)
        F.split_violin(ax, vu[ok_u], vr[ok_r], 0.0, F.MC["unc"], F.MC["rdf"], width=0.9)
        nb = int((w["rdf"] < w["unc"]).sum())
        ax.set_yscale("log")
        drawn = np.concatenate([vu[ok_u], vr[ok_r]])
        lo_, hi_ = ax.get_ylim()
        z_lo, z_top = np.log10(lo_), np.log10(drawn.max()) + 0.15
        hi_ = max(hi_, 10 ** (z_lo + (z_top - z_lo) / 0.82))               # the count text clears the violin tails
        if np.floor(np.log10(hi_)) - np.ceil(np.log10(lo_)) < 1:          # keep two labeled decades
            lo_ = 10 ** np.floor(np.log10(lo_))
        ax.set_ylim(lo_, hi_)
        ax.yaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_xlim(-0.6, 0.6)
        ax.set_xticks([-0.25, 0.25], ["vanilla", "RD data-\nderived"], fontsize=6.4)
        ax.grid(axis="x", visible=False)
        ax.text(0.5, 0.98, f"{nb} of {len(w)} pairs better", transform=ax.transAxes, ha="center", va="top", fontsize=6.3)
        F.labels(ax, title=F.SYS[s], ylabel=r"$W_1$ distance" if j == 0 else None)
        NUM["fig6"]["C"][s] = {"better": nb, "n": int(len(w)), "median_unc": float(np.median(w["unc"])),
                               "median_rdf": float(np.median(w["rdf"])), "n_inf_unc": int(np.isinf(w["unc"]).sum()),
                               "n_inf_rdf": int(np.isinf(w["rdf"]).sum()),
                               "n_out_unc": int((~ok_u).sum()), "n_out_rdf": int((~ok_r).sum())}
        if j == 0:
            F.panel(ax, letter, x=lx, y=ly)
            if header:
                ax.text(-0.36, 1.2, "distance to the true long-run distribution", transform=ax.transAxes, fontsize=7.0,
                        ha="left", va="bottom", color=F.INK)


def p6D(ax, letter="D", lx=-0.25, ly=1.04, wrap_title=False):
    df = F.factorial()
    NUM["fig6"]["D"] = {}
    pos, data_, cols_ = [], [], []
    for j, s in enumerate(F.SYSTEMS):
        for k_, m in enumerate(["l3a", "l3b"]):
            v = df[(df.system == s) & (df.model == m)].radius_ratio.astype(float).values
            v = v[np.isfinite(v)]
            pos.append(j * 2.6 + k_ * 1.0); data_.append(v); cols_.append(F.MC[m])
            NUM["fig6"]["D"].setdefault(m, {})[s] = {"max": float(np.max(v)), "median": float(np.median(v)),
                                                     "within": int(np.sum(v <= 1)), "n": int(len(v))}
    bp = ax.boxplot(data_, positions=pos, orientation="horizontal", widths=0.7, patch_artist=True, showfliers=True,
                    medianprops=dict(color="white", lw=1.4), whiskerprops=dict(lw=0.8), capprops=dict(lw=0.8),
                    flierprops=dict(marker="o", ms=2.5, mew=0))
    for patch, c, fl in zip(bp["boxes"], cols_, bp["fliers"]):
        patch.set_facecolor(c); patch.set_edgecolor(c)
        fl.set_markerfacecolor(c)
    for k_, ln in enumerate(bp["whiskers"]):
        ln.set_color(cols_[k_ // 2])
    for k_, ln in enumerate(bp["caps"]):
        ln.set_color(cols_[k_ // 2])
    ax.axvline(1, color=F.INK, lw=0.8, ls=(0, (3, 2)))
    ax.text(0.92, -0.55, "certified\nradius", fontsize=6.2, color=F.INK, ha="right", va="top")
    ax.set_xscale("log"); ax.set_xlim(3e-3, 2)
    ax.set_yticks([j * 2.6 + 0.5 for j in range(4)], [F.SYS[s] for s in F.SYSTEMS])
    ax.set_ylim(pos[-1] + 1.0, -0.8)
    ax.grid(axis="y", visible=False)
    n = len(data_[0])
    F.labels(ax, title=f"certified architectures,{chr(10) if wrap_title else ' '}{n} runs each",
             xlabel="measured long-run radius / certified radius")
    F.legend_models(ax, ["l3a", "l3b"], loc="lower left", fontsize=6.0, handletextpad=0.1, borderaxespad=0.1)
    F.panel(ax, letter, x=lx, y=ly)


# ================================================================= Fig. 7 (robustness)
METRICS7 = [("extrap_space_nrmse", "spatial\nextrapolation"), ("interp_nrmse", "interpolation"),
            ("field_err_interp", "field error\ninside the data"), ("field_err_far", "field error\nfar from the data"),
            ("e_temp", "temporal\nextrapolation")]


def p7A(ax, cax, letter="A", lx=-0.235, ly=1.13):
    df = F.factorial()
    seeds = F.seeds_of(df)
    NUM["fig7"].setdefault("A", {})
    short = {"S2": "VdP", "S3": "Hopf", "S5": "Lorenz", "S7": "RN"}
    rows = [(rg, w) for rg in F.REGIMES for w in (64, 256)]
    M = np.full((len(rows), len(METRICS7) * 4), np.nan)
    agree = np.zeros_like(M, dtype=bool)
    u = df[df.model == "unc"].set_index(F.KEY)
    d = df[df.model == "rdf"].set_index(F.KEY)
    for i, (rg, w) in enumerate(rows):
        for a, (met, _) in enumerate(METRICS7):
            for b, s in enumerate(F.SYSTEMS):
                idx = [(s, rg, w, sd) for sd in seeds]
                lr = np.log10(d.loc[idx, met].values / u.loc[idx, met].values)
                M[i, 4 * a + b] = np.median(lr)
                agree[i, 4 * a + b] = bool(np.all(lr < 0) or np.all(lr > 0))
    norm = Normalize(-1, 1)
    cmap = plt.get_cmap("RdBu_r")
    im = ax.imshow(np.clip(M, -1, 1), cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
    yy, xx = np.where(agree)
    ax.scatter(xx, yy, s=2.5, color=F.INK, lw=0)
    lor_t = 4 * 4 + 2
    ax.add_patch(Rectangle((lor_t - 0.5, -0.5), 1, len(rows), fc="none", ec=F.MUTED, hatch="////", lw=0.0))
    for a in range(1, len(METRICS7)):
        ax.axvline(4 * a - 0.5, color="white", lw=2.2)
    for i in range(2, len(rows), 2):
        ax.axhline(i - 0.5, color="white", lw=1.2)
    ax.set_xticks(range(4 * len(METRICS7)), [short[s] for _ in METRICS7 for s in F.SYSTEMS], fontsize=5.6)
    ax.set_yticks(range(len(rows)), [str(w) for _, w in rows], fontsize=5.8)
    for a, (_, lab) in enumerate(METRICS7):
        ax.text(4 * a + 1.5, -0.9, lab, ha="center", va="bottom", fontsize=6.5, color=F.INK, linespacing=1.1)
    for k_, rg in enumerate(F.REGIMES):
        ax.text(-1.6, 2 * k_ + 0.5, F.REG_LABEL[rg].replace(", ", ",\n"), ha="right", va="center", fontsize=6.2,
                color=F.INK, linespacing=1.1)
    ax.text(-0.9, -0.9, "width", ha="center", va="bottom", fontsize=5.8, color=F.MUTED)
    ax.tick_params(length=0)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = ax.figure.colorbar(im, cax=cax, ticks=[-1, -0.5, 0, 0.5, 1])
    cb.ax.set_yticklabels(["0.1", "0.3", "1", "3", "10"], fontsize=5.8)
    cax.text(0.5, 1.02, "ratio", transform=cax.transAxes, ha="center", va="bottom", fontsize=6.2)
    F.panel(ax, letter, x=lx, y=ly)
    ax.text(-0.2, 1.135, f"RD data-derived / vanilla in every factorial cell (median of {len(seeds)} seeds)",
            transform=ax.transAxes, fontsize=7.0, ha="left", va="bottom", color=F.INK)
    for a, (met, _) in enumerate(METRICS7):
        for b, s in enumerate(F.SYSTEMS):
            col = M[:, 4 * a + b]
            NUM["fig7"]["A"].setdefault(met, {})[s] = {"cells_better": int(np.sum(col < 0)), "cells": int(len(col)),
                                                        "min_ratio": float(10 ** col.min()),
                                                        "max_ratio": float(10 ** col.max())}
    worse = {}
    for a, (met, _) in enumerate(METRICS7):
        if met not in ("interp_nrmse", "field_err_interp", "e_temp"):
            continue
        for b, s in enumerate(F.SYSTEMS):
            if met == "e_temp" and s == "S5":
                continue
            for i, (rg, w) in enumerate(rows):
                if M[i, 4 * a + b] > np.log10(1.5):
                    worse[rg] = worse.get(rg, 0) + 1
    counts("fig7", n_seeds=len(seeds), n_cells=len(rows), cells_worse_1p5_by_regime=worse)


def p7B(axes, letter="B", lx=-0.3, ly=1.04, header=True):
    cap = F.load_campaign("capacity")
    ns = len(F.seeds_of(cap))
    NUM["fig7"].setdefault("B", {})
    for j, s in enumerate(["S3", "S5", "S7"]):
        ax = axes[j]
        dd = cap[cap.system == s].groupby(["model", "width"]).extrap_space_nrmse.median().unstack(0)
        for m in ["unc", "l1", "l3a"]:
            ax.plot(dd.index, dd[m], marker="o", ms=2.5, lw=1.1, color=F.MC[m],
                    label={"unc": "vanilla", "l1": "plain inward hinge", "l3a": "bounded drift"}[m])
        ax.axhline(dd["unc"].loc[256], color=F.MC["unc"], lw=0.7, ls=(0, (3, 2)))
        ax.set_xscale("log", base=2)
        ax.set_xticks([16, 64, 256], ["16", "64", "256"])
        ax.minorticks_off()
        F.labels(ax, title=F.SYS[s], ylabel="NRMSE" if j == 0 else None, xlabel="hidden width")
        NUM["fig7"]["B"][s] = {m: {int(w): float(dd[m].loc[w]) for w in dd.index} for m in ["unc", "l1", "l3a"]}
        if j == 0:
            if header:
                ax.text(-0.3, 1.18, f"capacity: spatial extrapolation (median of {ns} seeds)", transform=ax.transAxes,
                        fontsize=7.0, ha="left", va="bottom", color=F.INK)
            F.panel(ax, letter, x=lx, y=ly)
        if j == 1:
            ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.93), fontsize=5.5, handlelength=1.2, borderaxespad=0.1,
                      labelspacing=0.2)
    counts("fig7", capacity_seeds=ns)


def p7C(ax, letter="C", lx=-0.2, ly=1.04):
    df = F.factorial()
    NUM["fig7"].setdefault("C", {})
    rr = F.paired(df, "e_temp", F.LADDER)
    xg = np.linspace(-1.5, 2.5, 300)
    order = ["S7", "S5", "S3", "S2"]
    for i, s in enumerate(order):
        NUM["fig7"]["C"][s] = {}
        samples, cols_ = [], []
        for m in F.LADDER:
            v = rr[(rr.system == s) & (rr.model == m)].ratio.values
            if len(v) == 0 or np.allclose(v, 1):
                if len(v):
                    NUM["fig7"]["C"][s][m] = F.summary(v)
                    ax.plot([0, 0], [i, i + 0.85], color=F.MC[m], lw=1.6)
                continue
            samples.append(v); cols_.append(F.MC[m])
            NUM["fig7"]["C"][s][m] = F.summary(v)
        F.ridge(ax, samples, i, cols_, height=0.85, xgrid=xg, alpha=0.32)
        if s == "S5":
            ax.add_patch(Rectangle((-1.5, i - 0.05), 4.0, 1.0, fc="none", ec=F.MUTED, hatch="////", lw=0, alpha=0.5))
            ax.text(2.45, i + 0.75, "past decorrelation", fontsize=5.6, color=F.MUTED, ha="right")
    ax.axvline(0, color=F.MC["unc"], lw=0.9)
    ax.set_xlim(-1.5, 2.5); ax.set_ylim(-0.1, len(order) + 0.05)
    ax.set_xticks([-1, 0, 1, 2], ["0.1", "1", "10", "100"])
    ax.set_yticks([i + 0.3 for i in range(len(order))],
                  [F.SYS[s].replace(" ", "\n", 1) if s == "S7" else F.SYS[s] for s in order], fontsize=6.3)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    F.labels(ax, title=f"temporal extrapolation, {npairs(rr, 'S3', 'rdf')} pairs", xlabel="ratio to vanilla (log scale)")
    F.panel(ax, letter, x=lx, y=ly)
    F.legend_models(ax, F.LADDER, loc="upper right", ncol=1, fontsize=5.3, handletextpad=0.05, borderaxespad=0.05,
                    labelspacing=0.12)


def p7D(axes, letter="D", lx=-0.3, ly=1.04, header=True):
    df = F.factorial()
    u = df[df.model == "unc"].set_index(F.KEY)
    sw = F.load_campaign("sweeps")
    sw = sw[sw.extra.str.startswith("lam")].copy()
    sw["lam"] = sw.extra.str[3:].astype(float)
    lams = [0.01, 0.1, 1.0, 10.0]
    NUM["fig7"].setdefault("D", {})
    per_point = None
    for j, s in enumerate(F.SYSTEMS):
        ax = axes[j]
        NUM["fig7"]["D"][s] = {}
        for m in ["rdo_sh", "rdo_shn", "rdf"]:
            dd = sw[(sw.system == s) & (sw.model == m)]
            if len(dd) == 0:
                continue
            for met, ls in [("extrap_space_nrmse", "-"), ("interp_nrmse", (0, (3, 1.5)))]:
                med = []
                for lam in lams:
                    x = dd[dd.lam == lam].set_index(F.KEY)
                    per_point = len(x)
                    med.append(float(np.median(x[met] / u[met].reindex(x.index))))
                ax.plot(lams, med, color=F.MC[m], lw=1.1, ls=ls, marker="o", ms=2.2)
                NUM["fig7"]["D"][s].setdefault(m, {})[met] = dict(zip([str(l) for l in lams], med))
        ax.axhline(1, color=F.MC["unc"], lw=0.8)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_ylim(3e-4, 40)
        ax.set_xticks(lams, ["0.01", "0.1", "1", "10"])
        ax.minorticks_off()
        F.labels(ax, title=F.SYS[s], ylabel="ratio to vanilla" if j == 0 else None, xlabel=r"penalty weight $\lambda$")
        if j == 0:
            if header:
                ax.text(-0.3, 1.18, f"penalty strength (median of {per_point} pairs per point)", transform=ax.transAxes,
                        fontsize=7.0, ha="left", va="bottom", color=F.INK)
            F.panel(ax, letter, x=lx, y=ly)
        if j > 0:
            ax.set_yticklabels([])
    ax = axes[-1]
    ax.plot([], [], color=F.MUTED, lw=1.1, label="spatial extrapolation")
    ax.plot([], [], color=F.MUTED, lw=1.1, ls=(0, (3, 1.5)), label="interpolation")
    ax.legend(loc="lower right", fontsize=5.6, handlelength=1.8, borderaxespad=0.1)
    # the lambda = 1 sweep runs against the factorial runs of the same cell (bit-identical in v13: 60 of 60)
    one = sw[sw.lam == 1.0].set_index(["system", "model", "regime", "width", "seed"])
    fac = df.set_index(["system", "model", "regime", "width", "seed"])
    common = one.index.intersection(fac.index)
    same = int(sum(one.loc[i, "extrap_space_nrmse"] == fac.loc[i, "extrap_space_nrmse"] and
                   one.loc[i, "interp_nrmse"] == fac.loc[i, "interp_nrmse"] for i in common))
    counts("fig7", sweep_pairs_per_point=int(per_point), sweep_lambda1_identical=same, sweep_lambda1_n=int(len(common)),
           sweep_seeds=len(F.seeds_of(sw)))
