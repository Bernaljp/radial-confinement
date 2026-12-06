"""Fig. 2 of the paper.

    A  ||x(t)|| from 10 distant starts (median pair), spatial extrapolation and divergence of the 60 Lorenz pairs
       (panels.p2D and panels.p2E for the last two)
    B  fields in the two planes the trajectories move in (through the fixed points C+-, from the known parameters):
       true field and the field averaged over each kind of model, on the models' error
    C  radial component (x - c)^T f / r^2 on spheres r = 30 about the origin and about (0, 0, sigma + rho), equal-area
       maps: true field, vanilla (median pair), RD data-derived at width 64 and 256 (median pair's regime and seed)
    D  where each variant evaluates the penalty (panels.p3A)
    E  ratio to vanilla per system, 2 x 2 (panels.p3BE)

A, D and E use the factorial records (RADCONF_RECORDS). B and C use the 120 Lorenz models retrained by
capture_models.py (RADCONF_FIGURES/fig2/models), through analyze_models.py and field_slices.py (wing+ and wing-).

Usage: python reproducibility/figures/fig2.py      -> RADCONF_FIGURES/fig2.pdf, fig2.png, numbers/numbers_fig2.json
"""
import json
import logging
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

logging.getLogger("fontTools").setLevel(logging.ERROR)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import torch  # noqa: E402
torch.set_num_threads(4)
import figlib as F  # noqa: E402
import panels as P  # noqa: E402
import analyze_models as AM  # noqa: E402

RUNS = os.path.join(F.records(), "factorial")
MED = ("ms_noisyT", 3)                                   # median pair: multi-step, noisy derivatives, seed 3 (width 256)
VIO, RDC = F.MC["unc"], F.MC["rdf"]                      # vanilla, RD data-derived (paper colors)
G64, G256 = F.MC["rdf"], "#0e7350"                       # RD data-derived split by width (B)
INK, MUTED = F.INK, F.MUTED
BLOW = 1e4
NUM = {}
axC = []


def run(model, regime, width, seed):
    return f"S5__{model}__{regime}__h{width}__seed{seed}"


def runs(model):
    return [(run(model, reg, w, s), w) for reg in ["ss_noT", "ss_cleanT", "ss_noisyT", "ms_noT", "ms_cleanT",
                                                     "ms_noisyT"] for w in (64, 256) for s in range(5)]


# ---------------------------------------------------------------- page layout (inches from the top)
W = F.FULL_W
topA, hA = 0.33, 1.5                      # A: trajectories | spatial extrapolation | divergence, one row
XB0, XB1 = 1.25, 6.45                     # B and C share these columns; row labels sit left of XB0
headB = topA + hA + 0.72
topB = headB + 0.42
sB = (XB1 - XB0 - 3 * 0.08) / 4
hB = 2 * sB + 0.1
headC = topB + hB + 0.55
topC = headC + 0.42
hMap = 0.66
hC = 2 * hMap + 0.2
topE_head = topC + hC + 0.18 + 0.32       # D (coverage) | E (ratios, 2 x 2): header line of E
topE = topE_head + 0.62                   # first row of E's plots (header + legend + titles above)
sE = 1.2                                  # E plots are about square
top3 = topE                               # D's axes span E's two rows
hD = 2 * sE + 0.55
H = top3 + hD + 0.45
fig = plt.figure(figsize=(W, H))


def gs(nr, nc, top, height, left=0.5, right=None, **kw):
    right = W - 0.108 if right is None else right
    return fig.add_gridspec(nr, nc, left=left / W, right=right / W, top=1 - top / H, bottom=1 - (top + height) / H, **kw)


def header(letter, text, top, x_letter=0.04, x_text=0.26):
    fig.text(x_letter / W, 1 - (top - 0.02) / H, letter, fontsize=10, fontweight="bold", ha="left", va="top", color=INK)
    fig.text(x_text / W, 1 - top / H, text, fontsize=7.5, ha="left", va="top", color=INK)


# ================================================================ A: trajectories from distant starts
g = gs(1, 1, topA, hA, left=0.5, right=3.55)
ax = axA = fig.add_subplot(g[0, 0])
zu = np.load(os.path.join(RUNS, run("unc", MED[0], 256, MED[1]), "rollouts.npz"))
zr = np.load(os.path.join(RUNS, run("rdf", MED[0], 256, MED[1]), "rollouts.npz"))
t = zu["long_t"]
truth = zu["lorenz_true"]
tn = np.linalg.norm(truth[int(0.3 * len(truth)):], axis=1)
band = (float(tn.min()), float(tn.max()))
ax.axhspan(*band, color="#eeeeee", zorder=0, lw=0)
for v in band:
    ax.axhline(v, color="#8c8c8c", lw=0.6, zorder=1)
for z, col in [(zu, VIO), (zr, RDC)]:
    for k in range(z["long_norm"].shape[0]):
        ax.plot(t, z["long_norm"][k], color=col, lw=0.6, alpha=0.45)
ax.axhline(BLOW, color=INK, lw=0.7, ls=(0, (3, 2)))
ax.set_yscale("log"); ax.set_ylim(4, 4e6); ax.set_xlim(0, 20); ax.set_xticks([0, 5, 10, 15, 20])
ax.set_yticks([1e1, 1e2, 1e3, 1e4, 1e5]); ax.minorticks_off()
F.labels(ax, title="10 distant starts, median pair", ylabel=r"$\Vert x(t)\Vert$", xlabel="time")
ax.legend(handles=[Line2D([], [], color=VIO, lw=1.2, label="vanilla"),
                   Line2D([], [], color=RDC, lw=1.2, label="RD data-derived"),
                   Patch(fc="#eeeeee", ec="#8c8c8c", lw=0.6, label="true attractor"),
                   Line2D([], [], color=INK, lw=0.7, ls=(0, (3, 2)), label="divergence threshold")],
          loc="upper right", bbox_to_anchor=(1.0, 1.03), ncol=2, handlelength=1.4, columnspacing=0.8, fontsize=5.9)
F.panel(ax, "A", x=-0.04, y=1.02)
m20 = t <= 20 + 1e-9
NUM["A"] = {"band": band, "unc_peak_range": [float(zu["long_norm"].max(1).min()), float(zu["long_norm"].max())],
            "unc_n_cross": int((zu["long_norm"].max(1) > BLOW).sum()), "rdf_peak": float(zr["long_norm"].max()),
            "unc_max_after_t10_upto20": float(zu["long_norm"][:, (t > 10) & m20].max())}

# spatial extrapolation and divergence of all 60 pairs (old panels C and D of the Nov-15 figure; v14 panel functions)
g = gs(1, 2, topA, hA, left=4.25, right=7.092, width_ratios=[1.25, 1.0], wspace=0.6)
axA2 = [fig.add_subplot(g[0, 0]), fig.add_subplot(g[0, 1])]
P.p2D(axA2[0], "", lx=-0.4)
P.p2E(axA2[1], "", lx=-0.45)

# ================================================================ B: fields in the two planes the trajectories move in
# data/slice_wing+.npz and slice_wing-.npz from field_slices.py: planes through the nonzero fixed points C+-, spanned by
# the real and imaginary parts of the complex eigenvector of the true Jacobian there (known parameters); the C- frame is
# the mirror image of the C+ frame, so the true field looks the same in both. Per plane: the true field, the field
# averaged over the models of each kind, the 3-d error ||f - F|| of the individual models averaged over the models, and
# the training states within 2 of the plane (seed of the median pair).
from matplotlib.colors import LogNorm, ListedColormap  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402
enorm = LogNorm(3, 250)                   # about the 1st to 99th percentile of the errors in both planes
# full-contrast sequential map (light yellow: small error, dark red: large), the same scale in every plot
ecmap = plt.get_cmap("YlOrRd")
X3 = torch.load(os.path.join(AM.FIG2, "models", run("unc", MED[0], 256, MED[1]) + ".pt"),
                weights_only=False)["train_X"].reshape(-1, 3)
tree = cKDTree(X3)
colsB = [("F", "true field $F$", INK), ("unc", "vanilla\nmean of 60", VIO),
         ("rdf64", "RD data-derived, width 64\nmean of 30", G64),
         ("rdf256", "RD data-derived, width 256\nmean of 30", G256)]
rowsB = [("wing+", "plane of the wing\naround $C_+$"), ("wing-", "plane of the wing\naround $C_-$")]
gB = gs(2, 4, topB, hB, left=XB0, right=XB1, wspace=0.08 / sB, hspace=0.1 / sB)
axB = []
NUM["B"] = {}
for ri, (wing, rlabel) in enumerate(rowsB):
    S = np.load(os.path.join(AM.FIG2, f"slice_{wing}.npz"))
    hs, vs, e1, e2, c0 = S["hs"], S["vs"], S["e1"], S["e2"], S["center"]
    Hg, Vg = np.meshgrid(hs, vs)
    dgrid = tree.query(c0 + Hg.ravel()[:, None] * e1 + Vg.ravel()[:, None] * e2, k=1)[0].reshape(Hg.shape)
    tr_near = S["train_near"][::25]
    NUM["B"][wing] = {"center": c0, "e1": e1, "e2": e2, "window": [float(hs[0]), float(hs[-1]), float(vs[0]), float(vs[-1])],
                      "train_near_frac": float(S["train_near_frac"]), "max_dist_grid_to_data": float(dgrid.max())}
    for ci, (key, title, col) in enumerate(colsB):
        ax = fig.add_subplot(gB[ri, ci])
        axB.append(ax)
        U = S["F"] if key == "F" else S[f"{key}_mean"]
        if key != "F":
            E = S[f"{key}_err_models"]
            ax.pcolormesh(hs, vs, E, cmap=ecmap, norm=enorm, shading="auto", rasterized=True, zorder=0)
            NUM["B"][wing][key] = {"n": int(S[f"{key}_n"]), "median_err_window": float(np.median(E)),
                                   "median_err_within2_of_data": float(np.median(E[dgrid < 2])),
                                   "median_err_beyond5_from_data": float(np.median(E[dgrid > 5])),
                                   "max_err_window": float(E.max()),
                                   "median_err_of_mean_field_window": float(np.median(S[f"{key}_err_of_mean"]))}
        ax.scatter(tr_near[:, 0], tr_near[:, 1], s=0.25, color="#4d4d4d", alpha=0.4, lw=0, zorder=1, rasterized=True)
        ax.streamplot(hs, vs, U @ e1, U @ e2, color=col, density=0.7, linewidth=0.5, arrowsize=0.45, zorder=2)
        ax.plot([0], [0], marker="+", ms=5, mew=0.9, color=INK, zorder=4)
        ax.set_aspect("equal"); ax.set_xlim(hs[0], hs[-1]); ax.set_ylim(vs[0], vs[-1])
        ax.set_xticks([-10, 0, 10, 20]); ax.set_yticks([-10, 0, 10, 20])
        ax.tick_params(labelsize=6.0, length=2)
        ax.grid(False)
        if ri == 0:
            ax.set_title(title, fontsize=6.4, loc="center", pad=2.5, linespacing=1.05)
        if ci == 0:
            ax.set_ylabel("$s_2$", labelpad=1)
            ax.text(-0.36, 0.5, rlabel, transform=ax.transAxes, fontsize=6.6, ha="right", va="center", color=INK,
                    linespacing=1.1)
        else:
            ax.set_yticklabels([])
        if ri == 1:
            ax.set_xlabel("$s_1$", labelpad=1)
        else:
            ax.set_xticklabels([])
header("B", r"fields in the planes the trajectories move in (around the fixed points $C_\pm$)", headB)
caxB = fig.add_axes([(XB1 + 0.12) / W, 1 - (topB + hB) / H, 0.07 / W, hB / H])
cbB = fig.colorbar(plt.cm.ScalarMappable(norm=enorm, cmap=ecmap), cax=caxB, extend="both")
cbB.ax.tick_params(labelsize=6.0, length=2); cbB.outline.set_linewidth(0.4)
cbB.set_label(r"$\Vert f-F\Vert$ at each point, mean over models", fontsize=6.4, labelpad=2)

# ================================================================ C: radial component on spheres r = 30 about two centers
R_MAP = 30.0
CENTERS = [("about the origin", np.zeros(3)), (r"about $(0,0,\sigma+\rho)$", np.array([0.0, 0.0, 38.0]))]
lon = np.linspace(-np.pi, np.pi, 361)
lat = np.linspace(-np.pi / 2, np.pi / 2, 181)
LON, LAT = np.meshgrid(0.5 * (lon[1:] + lon[:-1]), 0.5 * (lat[1:] + lat[:-1]))
Uu = np.stack([np.cos(LAT) * np.cos(LON), np.cos(LAT) * np.sin(LON), np.sin(LAT)], -1).reshape(-1, 3)
nets = []
for m, w in [("unc", 256), ("rdf", 64), ("rdf", 256)]:
    pt = torch.load(os.path.join(AM.FIG2, "models", run(m, MED[0], w, MED[1]) + ".pt"), weights_only=False)
    nets.append(AM.build(pt).float())             # panels.py sets float64 as torch's default; the campaign used float32
cols = ["true field", "vanilla", "RD data-derived, width 64", "RD data-derived, width 256"]
mnorm = TwoSlopeNorm(0, -40, 40)
cmap = plt.get_cmap("RdBu_r")
gC = gs(2, 4, topC, hC, left=XB0, right=XB1, wspace=0.06, hspace=0.2 / hMap)
NUM["C"] = {}
wgt = np.cos(LAT)
for ri, (cname, c0) in enumerate(CENTERS):
    Xs = c0 + R_MAP * Uu
    fields = [AM.f_true(Xs)]
    for net in nets:
        with torch.no_grad():
            fields.append(net(torch.as_tensor(Xs, dtype=torch.float32)).double().numpy())
    for ci, (name, f) in enumerate(zip(cols, fields)):
        radc = (np.sum(R_MAP * Uu * f, 1) / R_MAP ** 2).reshape(LON.shape)
        ax = fig.add_subplot(gC[ri, ci], projection="mollweide")
        axC.append(ax)
        ax.pcolormesh(lon, lat, radc, cmap=cmap, norm=mnorm, shading="flat", rasterized=True)
        ax.contour(LON, LAT, radc, levels=[0], colors=INK, linewidths=0.5)
        ax.set_xticklabels([]); ax.set_yticklabels([]); ax.grid(False)
        share = float(np.sum(wgt * (radc > 0)) / np.sum(wgt))
        ax.text(0.5, -0.05, f"{100 * share:.0f}% outward", transform=ax.transAxes, fontsize=5.9, ha="center", va="top",
                color=INK)
        for sp in ax.spines.values():
            sp.set_linewidth(0.5); sp.set_edgecolor("#5b5b5b")
        if ri == 0:
            ax.set_title(name, fontsize=6.5, loc="center", pad=3)
        if ci == 0:
            ax.text(-0.06, 0.5, cname, transform=ax.transAxes, fontsize=6.6, ha="right", va="center", color=INK)
        NUM["C"][f"{name}, {cname}, r={R_MAP:.0f}"] = {"share_out": share, "min": float(radc.min()),
                                                       "max": float(radc.max())}
header("C", r"radial component $(x-c)^{\top}\! f/r^{2}$ on spheres of radius $r$ = 30 about a center $c$", headC)
cax = fig.add_axes([(XB1 + 0.12) / W, 1 - (topC + hC) / H, 0.07 / W, hC / H])
cb = fig.colorbar(plt.cm.ScalarMappable(norm=mnorm, cmap=cmap), cax=cax, extend="both")
cb.set_ticks([-40, -20, 0, 20, 40]); cb.ax.tick_params(labelsize=6.0, length=2); cb.outline.set_linewidth(0.4)
cb.ax.text(0.5, 1.05, "outward", transform=cb.ax.transAxes, fontsize=5.8, ha="center", va="bottom", color=MUTED)
cb.ax.text(0.5, -0.05, "inward", transform=cb.ax.transAxes, fontsize=5.8, ha="center", va="top", color=MUTED)

# ================================================================ D (coverage, was E) | E (ratios to vanilla, was F to I; 2 x 2)
topD = topE_head + 0.3                       # D's title sits level with E's legend; D ends level with E's bottom row
g = gs(1, 1, topD, topE + 2 * sE + 0.55 - topD, left=1.22, right=3.45)
axE = fig.add_subplot(g[0, 0])               # (name kept from the earlier layout: this is the coverage panel, now D)
fig.text(0.04 / W, 1 - (topE_head - 0.02) / H, "D", fontsize=10, fontweight="bold", ha="left", va="top", color=INK)
P.p3A(axE, "", lx=-0.5, ly=1.02,
      legend_kw=dict(loc="upper right", ncol=1, fontsize=6.0, handlelength=1.4, borderaxespad=0.3, labelspacing=0.3))
gE = gs(2, 2, topE, 2 * sE + 0.55, left=4.2, right=7.092, wspace=0.32, hspace=0.55 / sE)
axF = [fig.add_subplot(gE[i // 2, i % 2]) for i in range(4)]
P.p3BE(axF, ["E", "", "", ""], header=False)
leg = axF[-1].get_legend()                    # p3BE puts its model legend on the last axes (here the lower right one)
if leg is not None:
    leg.remove()
axF[2].set_ylabel("spatial extrapolation")
fig.text(3.98 / W, 1 - (topE_head - 0.02) / H, "E", fontsize=10, fontweight="bold", ha="left", va="top", color=INK)
fig.text(4.2 / W, 1 - topE_head / H, "ratio to vanilla (median and interquartile range of 60 pairs)", fontsize=7.0,
         ha="left", va="top", color=INK)
fig.legend(handles=[Line2D([], [], color=F.MC[m], marker="o", lw=0, ms=4.5, label=F.LABEL[m]) for m in F.LADDER],
           loc="upper left", bbox_to_anchor=(4.2 / W, 1 - (topE_head + 0.17) / H), ncol=2, fontsize=6.1,
           handletextpad=0.1, columnspacing=0.9, borderaxespad=0.0, labelspacing=0.25, frameon=False)
for t_ in axF[0].texts:                       # p3BE drew the letter for E at the first axes; the header letter replaces it
    if t_.get_text() == "E":
        t_.set_visible(False)

out = os.path.join(F.OUT, "fig2")
fig.savefig(out + ".pdf", bbox_inches="tight", pad_inches=0.04)
fig.savefig(out + ".png", bbox_inches="tight", pad_inches=0.04, dpi=220)
NUM["D_E_F_from_panels"] = {k: P.NUM[k] for k in ("fig2", "fig3")}


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


json.dump(clean(NUM), open(os.path.join(F.NUMS, "numbers_fig2.json"), "w"), indent=1)
print(json.dumps(clean({k: NUM[k] for k in ("B", "C")}), indent=1))
