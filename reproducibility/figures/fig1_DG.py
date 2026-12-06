#!/usr/bin/env python3
"""Simulations for panel D of Fig. 1: inside the confining ball the radial condition allows any behavior.

Needs only numpy and matplotlib (used by fig1.py; the plots are drawn by fig1D_options.draw):
    continuous Hopfield, 3 units (two stable stored states): trajectories settle
    random recurrent network, 64 units, gain g = 1.5: chaos
    Hopf normal form: limit cycle
    Lorenz (10, 28, 8/3), about the center (0, 0, sigma + rho): chaos
Every trajectory starts at radius 1.5 R^* from the center x^*, where R^* = (D / C)^(1 / (q - p)) is the crossover radius
of the analytic bound x^T F <= -C r^q + D r^p, so each start lies outside the region where the theorem confines the
motion. Same vector fields, parameters, RK4 integrator, steps and starts as theory_systems.py, ported to numpy.
"""
import logging
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

logging.getLogger("fontTools").setLevel(logging.ERROR)   # harmless font-timestamp warnings when embedding fonts

# =============================================================== parameters
# D: continuous Hopfield  dx/dt = T Phi(x) - Gamma x + I,  phi(x) = x^4 / (x^4 + 1)  (Hill activation)
T_CHN = np.array([[1, 2, 1], [1, 1, 2], [2, 1, 1]], float)    # circulant coupling (1, 2, 1)
G_CHN = np.diag([2.0, 3.0, 4.0])                               # damping Gamma
I_CHN = np.ones(3)                                             # constant input

# E: random recurrent network  dx/dt = -x + W tanh(x),  W_ij ~ N(0, g^2 / N), zero diagonal
N_RN, G_RN = 64, 1.5
W_RN = np.random.default_rng(20240117).standard_normal((N_RN, N_RN)) * (G_RN / np.sqrt(N_RN))
np.fill_diagonal(W_RN, 0.0)

# F: Hopf normal form  dx1/dt = mu x1 - omega x2 - r^2 x1,  dx2/dt = omega x1 + mu x2 - r^2 x2
MU, OMEGA = 0.5, 1.0

# G: Lorenz
SIG, RHO, BET = 10.0, 28.0, 8.0 / 3.0


# =============================================================== vector fields (rows of x are states)
def f_chn(x):
    phi = x ** 4 / (x ** 4 + 1.0)
    return phi @ T_CHN.T - x @ G_CHN.T + I_CHN


def f_rn(x):
    return -x + np.tanh(x) @ W_RN.T


def f_hopf(x):
    a, b = x[..., :1], x[..., 1:]
    r2 = a ** 2 + b ** 2
    return np.concatenate([MU * a - OMEGA * b - r2 * a, OMEGA * a + MU * b - r2 * b], -1)


def f_lorenz(x):
    a, b, c = x[..., 0:1], x[..., 1:2], x[..., 2:3]
    return np.concatenate([SIG * (b - a), a * (RHO - c) - b, a * b - BET * c], -1)


# =============================================================== integrator
def rk4(f, x0, t_end, dt):
    """Classical fourth-order Runge-Kutta with a fixed step. x0: [batch, n]. Returns [steps + 1, batch, n]."""
    x = np.array(np.atleast_2d(x0), float)
    steps = int(round(t_end / dt))
    out = np.empty((steps + 1,) + x.shape)
    out[0] = x
    for k in range(steps):
        k1 = f(x)
        k2 = f(x + 0.5 * dt * k1)
        k3 = f(x + 0.5 * dt * k2)
        k4 = f(x + dt * k3)
        x = x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        out[k + 1] = x
    return out


# =============================================================== analytic bounds and initial states
def r_star(C, D, p, q):
    """Crossover radius of -C r^q + D r^p: (D / C)^(1 / (q - p))."""
    return (D / C) ** (1.0 / (q - p))


# One entry per panel, in panel order. bound = (C, D, p, q) of x^T F <= -C r^q + D r^p about `center`
# (Appendix B for the neural models; exact for Hopf; Lorenz about (0, 0, sigma + rho)).
PANELS = [
    dict(letter="D", title="continuous Hopfield: two stored states", color="#332288", f=f_chn, n=3,
         center=np.zeros(3), t_end=12.0, dt=0.01, zoom=False,
         bound=(G_CHN.diagonal().min(), np.linalg.norm(T_CHN, 2) * np.sqrt(3) + np.linalg.norm(I_CHN), 1.0, 2.0)),
    dict(letter="E", title="random network: chaos", color="#882255", f=f_rn, n=N_RN,
         center=np.zeros(N_RN), t_end=60.0, dt=0.02, zoom=True,
         bound=(1.0, np.sqrt(N_RN) * np.linalg.norm(W_RN, 2), 1.0, 2.0)),
    dict(letter="F", title="Hopf: limit cycle", color="#117733", f=f_hopf, n=2,
         center=np.zeros(2), t_end=30.0, dt=0.01, zoom=False,
         bound=(1.0, MU, 2.0, 4.0)),
    dict(letter="G", title="Lorenz: chaos", color="#44AA99", f=f_lorenz, n=3,
         center=np.array([0.0, 0.0, SIG + RHO]), t_end=20.0, dt=0.002, zoom=True,
         bound=(min(SIG, 1.0, BET), BET * (SIG + RHO), 1.0, 2.0)),
]

START_FACTOR = 1.5                                   # starts at radius 1.5 R^* from the center
CHN_DIRECTIONS = np.array([[0.189, -0.198, 0.962],   # D uses two fixed directions, one near each stored state
                           [-0.897, -0.442, 0.029]])


def initial_states():
    """Two starts per panel at radius START_FACTOR * R^* from the center.

    Directions: standard normal draws from default_rng(3), one (2, n) block per panel in panel order. The block
    drawn for D is discarded (D uses CHN_DIRECTIONS); it is still drawn so that E, F and G get the same
    directions as in the published figure.
    """
    rng = np.random.default_rng(3)
    starts = {}
    for P in PANELS:
        U = rng.standard_normal((2, P["n"]))
        if P["letter"] == "D":
            U = CHN_DIRECTIONS
        U = U / np.linalg.norm(U, axis=1, keepdims=True)
        starts[P["letter"]] = P["center"] + START_FACTOR * r_star(*P["bound"]) * U
    return starts


def simulate_all():
    starts = initial_states()
    return {P["letter"]: rk4(P["f"], starts[P["letter"]], P["t_end"], P["dt"]) for P in PANELS}


# =============================================================== plotter
GRAY = "#5b5b5b"
STYLE = {
    "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 6.8, "ytick.labelsize": 6.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRAY, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.5, "axes.axisbelow": True,
    "mathtext.fontset": "cm", "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
    "axes.titlepad": 3.0, "axes.titlelocation": "left", "axes.labelpad": 2.0,
}
