"""Drawing of panel D of Fig. 1 (the four small plots): every coordinate of one trajectory, x_1 emphasized.

fig1.py calls draw(ax, spec, traj, ntraj=1, emph=[0], after_start=True): each system keeps its color, its coordinates are
drawn as lighter shades of it with x_1 thick, and the y-axis is set by the trajectory after the first 10% of the time
(the start, outside the confining ball, may leave the frame).
"""
import logging
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402

logging.getLogger("fontTools").setLevel(logging.ERROR)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fig1_DG as D  # noqa: E402

plt.rcParams.update(D.STYLE)
GRAY = "#5b5b5b"
SKIP = 0.10                                   # "after the start": the first 10% of the time is not used for the y-limits


def mix(c, w, t):
    """Blend color c with color w (white or black) by fraction t."""
    c, w = np.array(to_rgb(c)), np.array(to_rgb(w))
    return tuple((1 - t) * c + t * w)


def draw(ax, P, traj, ntraj, emph, after_start):
    """traj: [steps+1, 2, n]. Draws every coordinate of the first ntraj trajectories (deviation from the center)."""
    tt = np.arange(traj.shape[0]) * P["dt"]
    n = P["n"]
    if P["letter"] == "E":
        ntraj = 1                              # the random network: one trajectory only (64 coordinates)
    keep = tt >= SKIP * P["t_end"]
    lo, hi = np.inf, -np.inf
    for k in range(ntraj):
        base = P["color"] if k == 0 else GRAY
        y = traj[:, k, :] - P["center"]
        others = [i for i in range(n) if i not in emph]
        for j, i in enumerate(others):         # thin, lighter shades of the base color
            t_ = 0.45 + 0.3 * (j / max(len(others) - 1, 1)) if n > 3 else 0.5
            ax.plot(tt, y[:, i], color=mix(base, "white", t_), lw=0.35 if n > 3 else 0.6,
                    alpha=0.55 if n > 3 else 1.0, zorder=2 + k)
        for j, i in enumerate(emph):           # emphasized: full color, then a darker shade
            ax.plot(tt, y[:, i], color=base if j == 0 else mix(base, "black", 0.4), lw=1.25, zorder=5 + k)
        seg = y[keep] if after_start else y
        lo, hi = min(lo, seg.min()), max(hi, seg.max())
    pad = 0.06 * (hi - lo)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlim(0, tt[-1])
    ax.tick_params(labelsize=6.0)
    ax.margins(x=0)
