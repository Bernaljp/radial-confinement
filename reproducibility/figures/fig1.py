"""Fig. 1 of the paper.

    python reproducibility/figures/fig1.py [--out DIR]     # -> fig1.pdf and fig1.png in $RADCONF_FIGURES (figures_out/)

Panels A to C are drawn by the panel library (panels.p1A to p1C, from the vector fields in theory_systems.py; the radial
profiles of B are cached in RADCONF_FIGURES/cache/profiles.pkl). Panel D (four small plots) uses the simulations of
fig1_DG.py drawn by fig1D_options.draw. No training records are needed.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import torch  # noqa: E402
torch.set_num_threads(4)
import matplotlib.pyplot as plt  # noqa: E402

import figlib as F  # noqa: E402
import panels as P  # noqa: E402
from layouts_spec import letter  # noqa: E402
import fig1_DG as D  # noqa: E402
import fig1D_options as DO  # noqa: E402


def L(old):
    return letter("A", old)


def fig1():
    fig = plt.figure(figsize=(F.FULL_W, 5.7))
    gs = fig.add_gridspec(2, 12, height_ratios=[1.0, 1.05], hspace=0.42, wspace=1.7,
                          left=0.07, right=0.985, top=0.955, bottom=0.07)
    P.p1A(fig.add_subplot(gs[0, 0:4]), L("1A"))
    P.p1B(fig.add_subplot(gs[0, 5:12]), L("1B"))
    axc = fig.add_subplot(gs[1, 0:4])
    P.p1C(axc, L("1C"))
    axc.set_title("where radial confinement does not apply")
    axc.text(1.25, -0.12, r"$h<0$: inward" + "\nin every direction", fontsize=6.6, color=F.MUTED, ha="left", va="top",
             linespacing=1.1)
    trajs = D.simulate_all()
    style = {k: v for k, v in D.STYLE.items() if k not in ("font.family", "font.sans-serif")}   # one font for the figure
    with plt.rc_context(style):
        sub = gs[1, 5:12].subgridspec(2, 2, hspace=0.75, wspace=0.3)
        for j, spec in enumerate(D.PANELS):
            ax = fig.add_subplot(sub[j // 2, j % 2])
            # one trajectory, every coordinate, x_1 thick, y-axis set by the trajectory after the first 10% of the time
            DO.draw(ax, spec, trajs[spec["letter"]], ntraj=1, emph=[0], after_start=True)
            ax.set_title(spec["title"], fontsize=7.0, color=spec["color"])
            ax.set_xlabel("time", fontsize=6.6, labelpad=1)
            ax.set_ylabel(r"$x_i-x^*_i$", fontsize=6.8)
            if j == 0:      # one letter for the four plots
                ax.text(-0.16, 1.04, "D", transform=ax.transAxes, fontsize=10, fontweight="bold", ha="right",
                        va="bottom", color="#1f1f1f")
    return fig


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=F.OUT)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    F.save(fig1(), "fig1", a.out)
