"""Shared style and data utilities for the paper's figures (panel library in panels.py, layouts in layout.py).

Records: the environment variable RADCONF_RECORDS points to the folder that holds the campaigns (factorial/, sweeps/,
capacity/, ablation6/; one subfolder per run with metrics.json and rollouts.npz), as written by scripts/run_grid.py.
Outputs (figures, numbers, caches and the data of the retraining steps) go to RADCONF_FIGURES (default: figures_out/
in the repository). Counts (pairs, seeds, runs) are always read from the data, never written as constants.
Conventions: paired ratios model / vanilla per (system, regime, width, seed); illustrations use the median pair
(middle rank of the n pairs).
"""
from __future__ import annotations

import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
RES = os.path.abspath(os.environ["RADCONF_RECORDS"]) if os.environ.get("RADCONF_RECORDS") else None
CAMPAIGNS = {"factorial": "factorial", "ablation6": "ablation6", "capacity": "capacity", "sweeps": "sweeps"}
FACT_CONFIG = os.path.join(REPO, "configs", "factorial.yaml")
OUT = os.path.abspath(os.environ.get("RADCONF_FIGURES", os.path.join(REPO, "figures_out")))
DATA = os.path.join(OUT, "cache")
THEORY = os.path.join(OUT, "cache")
NUMS = os.path.join(OUT, "numbers")
for d in (DATA, THEORY, NUMS):
    os.makedirs(d, exist_ok=True)


def records():
    """The records folder (RADCONF_RECORDS); only the figures drawn from training runs need it."""
    if RES is None:
        raise SystemExit("set RADCONF_RECORDS to the folder that holds factorial/, sweeps/, capacity/ and ablation6/")
    return RES
WORD = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}


def run_path(key, run):
    """Folder of one run of a campaign (key: factorial, ablation6, capacity, sweeps)."""
    return os.path.join(records(), CAMPAIGNS[key], run)

# ---------------------------------------------------------------- style (print size: 7.2 in = full Science width)
FULL_W = 7.2
plt.rcParams.update({
    "font.family": "Liberation Sans", "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5,
    "xtick.labelsize": 6.8, "ytick.labelsize": 6.8, "legend.fontsize": 6.8, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#5b5b5b", "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.minor.size": 1.5, "ytick.minor.size": 1.5, "xtick.minor.width": 0.5, "ytick.minor.width": 0.5,
    "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.5, "axes.axisbelow": True,
    "mathtext.fontset": "cm", "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300, "figure.dpi": 150,
    "lines.linewidth": 1.1, "axes.titlepad": 3.0, "axes.titlelocation": "left", "axes.labelpad": 2.0,
})
INK, MUTED, FAINT = "#1f1f1f", "#5b5b5b", "#a9a9a9"

# One color per model, the same as in the review deck and the explainer decks.
MC = {"unc": "#4a3aa7", "rdo": "#e34948", "rdo_sh": "#eb6834", "rdo_shn": "#eda100", "rdf": "#1baf7a",
      "rdf_lc": "#008300", "l1": "#2a78d6", "lcol": "#e87ba4", "l3a": "#8c564b", "l3b": "#c2185b",
      "l3c": "#00838f", "l2": "#7f7f7f"}
LABEL = {"unc": "vanilla", "rdo": "RD as specified", "rdo_sh": "RD + shell", "rdo_shn": "RD + shell, normalized",
         "rdf": "RD data-derived", "l1": "plain inward hinge", "l3a": "bounded drift",
         "l3b": "Lipschitz contraction", "rdf_lc": "RD + learned center", "lcol": "weak inward-growth penalty",
         "l2": "gradient + rotation"}
SHORT = {"unc": "vanilla", "rdo": "as\nspecified", "rdo_sh": "+ shell", "rdo_shn": "+ normal-\nized",
         "rdf": "data-\nderived", "l1": "plain\nhinge", "l3a": "bounded\ndrift", "l3b": "Lipschitz"}
LADDER = ["rdo", "rdo_sh", "rdo_shn", "rdf"]

# Systems: a separate palette (Tol muted), used only where systems, not models, carry the color.
SYSTEMS = ["S2", "S3", "S5", "S7"]
SYS = {"S1": "linear spiral", "S2": "Van der Pol", "S3": "Hopf", "S4": "double well", "S5": "Lorenz",
       "S7": "random network", "CHN": "continuous Hopfield", "MHN": "modern Hopfield (reduced)"}
SC = {"CHN": "#332288", "MHN": "#AA4499", "S7": "#882255", "S3": "#117733", "S5": "#44AA99", "S2": "#999933",
      "S4": "#88CCEE", "S1": "#DDCC77"}
SMARK = {"S2": "s", "S3": "o", "S5": "D", "S7": "^", "S1": "v", "S4": "P", "CHN": "o", "MHN": "s"}
REGIMES = ["ss_noT", "ss_cleanT", "ss_noisyT", "ms_noT", "ms_cleanT", "ms_noisyT"]
REG_LABEL = {"ss_noT": "single-step, no derivatives", "ss_cleanT": "single-step, clean derivatives",
             "ss_noisyT": "single-step, noisy derivatives", "ms_noT": "multi-step, no derivatives",
             "ms_cleanT": "multi-step, clean derivatives", "ms_noisyT": "multi-step, noisy derivatives"}
KEY = ["system", "regime", "width", "seed"]
FROZEN = 0.1


def ylab(ax, text, x=0.0, y=1.02, **kw):
    """Horizontal axis label above the axes (no rotated text in any figure)."""
    ax.set_ylabel("")
    ax.text(x, y, text, transform=ax.transAxes, ha=kw.pop("ha", "left"), va="bottom",
            fontsize=kw.pop("fontsize", 7.0), color=kw.pop("color", INK), **kw)


def labels(ax, title=None, ylabel=None, xlabel=None, title_color=None):
    """Axis convention for the paper figures: a short vertical y-label and a short title above the panel."""
    if title is not None:
        ax.set_title(title, color=title_color or INK)
    if ylabel is not None:
        ax.set_ylabel(ylabel)
    if xlabel is not None:
        ax.set_xlabel(xlabel)


def table(ax, M, rows, cols, fmt="{:.2f}", cmap="RdBu_r", norm=None, text=None, fontsize=6.4, row_colors=None,
          col_colors=None, mask=None):
    """Heatmap table with the value printed in every cell (white text on dark cells)."""
    from matplotlib.colors import LogNorm
    cm = plt.get_cmap(cmap)
    norm = norm or LogNorm(0.1, 10)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if mask is not None and mask[i, j]:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fc="white", ec="#dddddd", hatch="////", lw=0.4))
                ax.text(j, i, "n/a", ha="center", va="center", fontsize=fontsize - 0.4, color=MUTED)
                continue
            c = cm(norm(v))
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fc=c, ec="white", lw=1.2))
            lum = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
            ax.text(j, i, (text[i][j] if text is not None else fmt.format(v)), ha="center", va="center",
                    fontsize=fontsize, color="white" if lum < 0.5 else INK)
    ax.set_xlim(-0.5, M.shape[1] - 0.5); ax.set_ylim(M.shape[0] - 0.5, -0.5)
    ax.set_xticks(range(M.shape[1]), cols); ax.set_yticks(range(M.shape[0]), rows)
    ax.tick_params(length=0); ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    if row_colors:
        for tl, c in zip(ax.get_yticklabels(), row_colors):
            tl.set_color(c)
    if col_colors:
        for tl, c in zip(ax.get_xticklabels(), col_colors):
            tl.set_color(c)
    return cm, norm


def waffle(ax, values, cmap="Purples", vmax=1.0, ncol=6, empty="#f2f2f2"):
    """One square per pair, colored by its value (0 drawn as an empty square)."""
    cm = plt.get_cmap(cmap)
    for k, v in enumerate(values):
        i, j = divmod(k, ncol)
        fc = empty if v <= 0 else cm(0.25 + 0.75 * min(v / vmax, 1.0))
        ax.add_patch(plt.Rectangle((j, -i), 0.88, 0.88, fc=fc, ec="none"))
    nrow = int(np.ceil(len(values) / ncol))
    ax.set_xlim(-0.1, ncol); ax.set_ylim(-nrow + 0.85, 0.98)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)


def robust_kde(z):
    """Gaussian KDE with Silverman's robust bandwidth 0.9 min(sd, IQR/1.34) n^(-1/5), so outliers do not oversmooth."""
    from scipy.stats import gaussian_kde
    z = np.asarray(z, float)
    sd = z.std(ddof=1)
    iqr = np.subtract(*np.quantile(z, [0.75, 0.25]))
    h = 0.9 * min(sd, iqr / 1.34 if iqr > 0 else sd) * len(z) ** (-0.2)
    return gaussian_kde(z, bw_method=max(h, 1e-3) / sd)


def split_violin(ax, left, right, x, cl, cr, width=0.8, log=True):
    """Two half violins (left: first sample, right: second) with their medians, on a log axis if log=True."""
    from scipy.stats import gaussian_kde
    for vals, col, side in [(left, cl, -1), (right, cr, 1)]:
        v = np.asarray(vals, float); v = v[np.isfinite(v) & (v > 0)] if log else v[np.isfinite(v)]
        z = np.log10(v) if log else v
        grid = np.linspace(z.min() - 0.15, z.max() + 0.15, 200)
        dens = robust_kde(z)(grid)
        dens = dens / dens.max() * width / 2
        yy = 10 ** grid if log else grid
        ax.fill_betweenx(yy, x, x + side * dens, color=col, alpha=0.45, lw=0)
        ax.plot(x + side * dens, yy, color=col, lw=0.8)
        med = np.median(v)
        ax.plot([x, x + side * width * 0.42], [med, med], color=col, lw=1.8, solid_capstyle="butt")


def ridge(ax, samples, y0, colors, height=0.9, xgrid=None, alpha=0.4):
    """Overlaid density ridges (log10 values) on one baseline y0; returns the medians."""
    from scipy.stats import gaussian_kde
    meds = []
    for v, col in zip(samples, colors):
        v = np.asarray(v, float); v = v[np.isfinite(v) & (v > 0)]
        z = np.log10(v)
        d = robust_kde(z)(xgrid)
        d = d / d.max() * height
        ax.fill_between(xgrid, y0, y0 + d, color=col, alpha=alpha, lw=0)
        ax.plot(xgrid, y0 + d, color=col, lw=0.9)
        m = float(np.median(z)); meds.append(10 ** m)
        ax.plot([m, m], [y0, y0 + height * 0.95], color=col, lw=1.2, ls=(0, (2, 1)))
    return meds


def panel(ax_or_fig, letter, x=-0.02, y=1.0, fig=None, **kw):
    """Bold panel letter in the top-left corner (Science style: A, B, C)."""
    if fig is not None:
        fig.text(x, y, letter, fontsize=10, fontweight="bold", ha="left", va="top", color=INK, **kw)
    else:
        ax_or_fig.text(x, y, letter, transform=ax_or_fig.transAxes, fontsize=10, fontweight="bold",
                       ha="right", va="bottom", color=INK, **kw)


def save(fig, name, out=None):
    out = out or OUT
    os.makedirs(out, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), facecolor="white")
    plt.close(fig)
    print("wrote", os.path.join(out, name))


def write_numbers(name, nums):
    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    with open(os.path.join(NUMS, f"{name}.json"), "w") as f:
        json.dump(nums, f, indent=1, default=conv)


# ---------------------------------------------------------------- data
def _parse(run):
    tok = run.split("__")
    rec = {"system": tok[0], "model": tok[1], "regime": "", "width": 64, "seed": 0, "extra": ""}
    for t in tok[2:]:
        if t.startswith("seed"):
            rec["seed"] = int(t[4:])
        elif t.startswith("h") and t[1:].isdigit():
            rec["width"] = int(t[1:])
        elif t[:3] in ("ss_", "ms_"):
            rec["regime"] = t
        else:
            rec["extra"] = t
    return rec


def amplitude(z, system):
    """Long-run amplitude relative to the truth (frozen if below FROZEN).

    Oscillators (S2, S3): median over the 6 stored trajectories of the largest per-coordinate standard
    deviation over the second half of the rollout, divided by the same for the truth (as in the decks).
    Chaotic systems (S5, S7): mean per-coordinate standard deviation of the single long rollout after a
    30% transient, divided by the truth's. NaN if the long rollout is missing or non-finite.
    """
    if system in ("S2", "S3", "S1", "S4"):
        p, t = z["traj_pred_ov"], z["traj_true_ov"]
        h = p.shape[1] // 2
        return float(np.median(p[:, h:, :].std(axis=1).max(axis=1)) / np.median(t[:, h:, :].std(axis=1).max(axis=1)))
    if "lorenz_pred" not in z.files:
        return np.nan
    p, t = z["lorenz_pred"], z["lorenz_true"]
    if not np.all(np.isfinite(p)):
        return np.nan
    k = int(0.3 * len(p))
    return float(p[k:].std(axis=0).mean() / t[k:].std(axis=0).mean())


def e_temp(z):
    """Temporal extrapolation: mean per-time NRMSE over (T_train, 3 T_train] (pooled over 30 trajectories)."""
    post = z["t_ext"] > float(z["t_train_end"])
    return float(np.nanmean(z["err_vs_time"][post]))


def load_campaign(campaign, derived=False, refresh=False):
    """metrics.json of every run in a campaign (+ rollout-derived metrics if derived=True), cached.

    `campaign` is a key of CAMPAIGNS (factorial, ablation6, capacity, sweeps) or a run-folder name."""
    campaign = CAMPAIGNS.get(campaign, campaign)
    cache = os.path.join(DATA, f"{campaign}{'_derived' if derived else ''}.pkl")
    if os.path.exists(cache) and not refresh:
        return pd.read_pickle(cache)
    rows = []
    for f in sorted(glob.glob(os.path.join(records(), campaign, "*", "metrics.json"))):
        run = os.path.basename(os.path.dirname(f))
        rec = _parse(run)
        rec["run"] = run
        j = json.load(open(f))
        rec.update({k: v for k, v in j["metrics"].items() if isinstance(v, (int, float)) or v is None})
        if derived:
            z = np.load(os.path.join(os.path.dirname(f), "rollouts.npz"))
            rec["e_temp"] = e_temp(z)
            rec["amp"] = amplitude(z, rec["system"])
        rows.append(rec)
    df = pd.DataFrame(rows)
    df.to_pickle(cache)
    return df


def factorial(refresh=False):
    return load_campaign("factorial", derived=True, refresh=refresh)


def seeds_of(df):
    return sorted(int(s) for s in df.seed.unique())


def paired(df, metric, models, systems=None):
    """Paired ratios model / vanilla per (system, regime, width, seed)."""
    base = df[df.model == "unc"].set_index(KEY)[metric]
    out = []
    for m in models:
        d = df[df.model == m].set_index(KEY)[metric]
        r = (d / base.reindex(d.index)).rename("ratio").reset_index().assign(model=m)
        out.append(r)
    out = pd.concat(out, ignore_index=True)
    if systems is not None:
        out = out[out.system.isin(systems)]
    return out


def strip(ax, values, x, color, rng, width=0.11, s=6, clip=None, alpha=0.5, bar=0.13, lw=2.0):
    """Dots for pairs (jittered) and a bar for the median; returns the median."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if clip is not None:
        v = np.clip(v, *clip)
    ax.scatter(x + rng.uniform(-width / 2, width / 2, len(v)), v, s=s, color=color, alpha=alpha, lw=0, zorder=2)
    med = float(np.median(v)) if len(v) else np.nan
    ax.plot([x - bar, x + bar], [med, med], color=color, lw=lw, solid_capstyle="round", zorder=3)
    return med


def summary(r):
    """Median and 'k of n better' for a vector of paired ratios (inf counts as worse, NaN dropped)."""
    r = np.asarray(r, float)
    r = r[~np.isnan(r)]
    return {"median": float(np.median(r)), "better": int(np.sum(r < 1)), "n": int(len(r)),
            "q25": float(np.quantile(r, 0.25)), "q75": float(np.quantile(r, 0.75))}


def legend_models(ax, models, **kw):
    h = [Line2D([], [], color=MC[m], marker="o", lw=0, ms=4, label=LABEL[m]) for m in models]
    return ax.legend(handles=h, **kw)
