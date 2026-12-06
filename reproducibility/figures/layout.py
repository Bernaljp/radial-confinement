"""Figures 3 and 4 and figs. S1 to S3 of the paper, composed from the panel library (panels.py).

    python reproducibility/figures/layout.py                 # all five, into $RADCONF_FIGURES (default figures_out/)
    python reproducibility/figures/layout.py --only fig3     # a subset

Needs RADCONF_RECORDS (the factorial, ablation6, capacity and sweeps records) and, for panel A of Fig. 4, the fields of
the four retrained Hopf models (retrain_capture.py). Figures 1 and 2 are drawn by fig1.py and fig2.py. Positions are in
inches (Page.gs: distance from the top edge and height). Writes numbers/figK.json for the panels drawn.
"""
import argparse
import os
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--only", nargs="*", default=None)
args = ap.parse_args()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from layouts_spec import letter  # noqa: E402

import torch  # noqa: E402
torch.set_num_threads(4)                     # these computations are small
import matplotlib.pyplot as plt  # noqa: E402

import figlib as F  # noqa: E402
import panels as P  # noqa: E402

W = F.FULL_W


class Page:
    def __init__(self, h, w=W):
        self.fig = plt.figure(figsize=(w, h))
        self.W, self.H = w, h

    def gs(self, nr, nc, top, height, left=0.5, right=None, **kw):
        right = self.W - 0.108 if right is None else right
        return self.fig.add_gridspec(nr, nc, left=left / self.W, right=right / self.W, top=1 - top / self.H,
                                     bottom=1 - (top + height) / self.H, **kw)

    def ax(self, spec, **kw):
        return self.fig.add_subplot(spec, **kw)


def L(old):
    return letter("A", old)


# ---------------------------------------------------------------- blocks
def block_5A(pg, top, height=1.5):
    g = pg.gs(1, 5, top, height, left=0.288, right=6.696, width_ratios=[1, 1, 1, 1, 0.07], wspace=0.12)
    P.p5A([pg.ax(g[0, j]) for j in range(4)], pg.ax(g[0, 4]), L("5A"))


def block_5BE(pg, top):
    g = pg.gs(1, 4, top, 1.4, left=0.612, wspace=0.42)
    P.p5BE([pg.ax(g[0, j]) for j in range(4)], [L(o) for o in ["5B", "5C", "5D", "5E"]])


def block_7A(pg, top):
    g = pg.gs(1, 2, top, 2.52, left=1.44, right=6.876, width_ratios=[1, 0.018], wspace=0.03)
    P.p7A(pg.ax(g[0, 0]), pg.ax(g[0, 1]), L("7A"))


def block_7BCD(pg, top):
    g = pg.gs(1, 4, top, 1.72, left=0.54, width_ratios=[1, 1, 1, 1.75], wspace=0.42)
    P.p7B([pg.ax(g[0, j]) for j in range(3)], L("7B"))
    P.p7C(pg.ax(g[0, 3]), L("7C"))
    g = pg.gs(1, 4, top + 1.72 + 0.7, 1.08, left=0.54, wspace=0.3)
    P.p7D([pg.ax(g[0, j]) for j in range(4)], L("7D"))
    return top + 1.72 + 0.7 + 1.08


def block_4AB(pg, top, h=1.65, band=0.42):
    """4A's axes start `band` inches lower than 4B's: the band holds 4A's legend, under 4A's title, and the two
    titles stay level."""
    gA = pg.gs(1, 2, top + band, h - band, left=0.612, wspace=0.3)
    gB = pg.gs(1, 2, top, h, left=0.612, wspace=0.3)
    P.p4A(pg.ax(gA[0, 0]), L("4A"), band_in=band)
    P.p4B(pg.ax(gB[0, 1]), L("4B"))
    return top + h


def block_dynamics(pg, top, h=1.45, gap=0.75):
    """6B as a tall table on the left; 6C above 6D on the right (rows share the 6B height)."""
    total = 2 * h + gap
    g = pg.gs(1, 1, top, total, left=1.25, right=3.45)
    P.p6B(pg.ax(g[0, 0]), L("6B"), lx=-0.5, ly=1.06, wrap_title=True)
    g = pg.gs(1, 2, top, h, left=4.3, wspace=0.5)
    P.p6C([pg.ax(g[0, 0]), pg.ax(g[0, 1])], L("6C"), lx=-0.36, ly=1.04)
    g = pg.gs(1, 1, top + h + gap, h, left=4.85)
    P.p6D(pg.ax(g[0, 0]), L("6D"), lx=-0.3, ly=1.04)
    return top + total


# ---------------------------------------------------------------- figures
def A_fig3():
    pg = Page(8.45)
    top2 = block_4AB(pg, 0.36) + 0.76
    g = pg.gs(1, 2, top2, 1.836, left=1.08, right=7.092, width_ratios=[0.85, 1.6], wspace=0.08)
    axc = pg.ax(g[0, 0])
    axd = pg.ax(g[0, 1], sharey=axc)
    P.p4CD(axc, axd, [L("4C"), L("4D")])
    block_7A(pg, top2 + 1.836 + 1.02)
    return pg.fig


def A_fig4():
    pg = Page(9.25)
    block_5A(pg, 0.36)                    # its circle legend sits under the maps
    top2 = 0.36 + 1.5 + 0.97              # room for that legend, then the B-E header line (with the model legend)
    block_5BE(pg, top2)
    block_dynamics(pg, top2 + 1.4 + 1.0)
    return pg.fig


def A_figS1():
    pg = Page(4.3)
    g = pg.gs(1, 1, 0.33, 1.523, left=0.468, right=7.092)
    P.p2A(pg.ax(g[0, 0]), L("2A"), lx=-0.02)
    g = pg.gs(1, 1, 0.33 + 1.523 + 0.98, 1.254, left=1.44, right=6.48)
    P.p3F(pg.ax(g[0, 0]), L("3F"), lx=-0.24, ly=1.15)
    return pg.fig


def A_figS2():
    pg = Page(4.3)
    g = pg.gs(1, 1, 0.66, 0.98, left=1.8, right=6.696)
    P.p5F(pg.ax(g[0, 0]), L("5F"), lx=-0.33, ly=1.25)
    g = pg.gs(1, 1, 0.66 + 0.98 + 0.45, 1.82, left=0.62, right=4.3)
    sub = g[0, 0].subgridspec(3, 1, hspace=0.18)
    P.p6A([pg.ax(sub[i]) for i in range(3)], L("6A"), lx=-0.1, ly=1.06)
    return pg.fig


def A_figS3():
    pg = Page(4.35)
    block_7BCD(pg, 0.48)
    return pg.fig


BUILD = {"fig3": A_fig3, "fig4": A_fig4, "figS1": A_figS1, "figS2": A_figS2, "figS3": A_figS3}

if __name__ == "__main__":
    for name in (args.only or list(BUILD)):
        F.save(BUILD[name](), name, F.OUT)
    P.write_numbers(merge=args.only is not None)
