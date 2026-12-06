"""Table B2: equilibria, stability and energy bounds of small Hill networks for increasing damping (static).

CHN dx/dt = T phi(x) - Gamma x + I with phi(s) = s^4 / (s^4 + 1) (Hill exponent 4, half-saturation 1), I = (1, ..., 1),
Gamma = diag(g, g + 1, ..., g + d - 1) and the couplings of the worked examples (d = 2; circulant for d = 3, 4).
Energy-like function E(V) = -1/2 V^T T_s V + sum_i gamma_i int_0^{V_i} phi^{-1} - I^T V with V = phi(x) in [0, 1)^d;
its bound E_max = 1/2 sum |T_s,ij| + sum_i gamma_i B(5/4, 3/4) + sum |I_i|, since int_0^1 phi^{-1} = B(5/4, 3/4).
Equilibria: all roots in the box [0, x_max]^d (they lie there because phi >= 0 and I > 0), found by Newton's
method from a grid of starts and deduplicated. Prints a markdown table:

    python reproducibility/figures/table_b2.py > figures_out/table_B2.md
"""
import itertools

import numpy as np
from scipy.optimize import fsolve
from scipy.special import beta as Beta

TS = {2: np.array([[1, 2], [1, 1]], float),
      3: np.array([[1, 2, 1], [1, 1, 2], [2, 1, 1]], float),
      4: np.array([[1, 2, 1, 1], [1, 1, 2, 1], [1, 1, 1, 2], [2, 1, 1, 1]], float)}
phi = lambda x: x ** 4 / (x ** 4 + 1.0)
dphi = lambda x: 4 * x ** 3 / (x ** 4 + 1.0) ** 2
BINT = Beta(1.25, 0.75)


def analyze(d, g):
    T = TS[d]
    G = np.diag(g + np.arange(d, dtype=float))
    I = np.ones(d)
    F = lambda x: T @ phi(x) - G @ x + I
    J = lambda x: T * dphi(x)[None, :] - G
    xmax = (np.abs(T).sum(1) + 1) / np.diag(G)
    eq = []
    grids = [np.linspace(0, xm, 7) for xm in xmax]
    for x0 in itertools.product(*grids):
        x, info, ier, _ = fsolve(F, np.array(x0), fprime=J, full_output=True, xtol=1e-13)
        if ier == 1 and np.max(np.abs(F(x))) < 1e-10 and np.all(x > -1e-9):
            if not any(np.linalg.norm(x - e) < 1e-6 for e in eq):
                eq.append(x)
    eq.sort(key=lambda e: -np.linalg.norm(e))
    Ts = 0.5 * (T + T.T)
    Emax = 0.5 * np.abs(Ts).sum() + np.diag(G).sum() * BINT + np.abs(I).sum()
    out = []
    for e in eq:
        ev = np.linalg.eigvals(J(e))
        out.append((e, ev, bool(np.all(ev.real < 0)), float(np.linalg.norm(ev))))
    return Emax, out


def fm(v, k=3):
    return f"{v:.{k}f}".replace("-", "−")


rows = []
for d in (2, 3, 4):
    for g in (1, 2, 3, 5, 10, 25):
        Emax, out = analyze(d, g)
        stab = [o for o in out if o[2]]
        uns = [o for o in out if not o[2]]
        eqs = "; ".join("(" + ", ".join(fm(v) for v in o[0]) + ")" for o in stab)
        maxre = max(float(o[1].real.max()) for o in stab)
        att = ", ".join(fm(o[3], 2) for o in stab)
        gam = "(" + ", ".join(str(int(v)) for v in g + np.arange(d)) + ")"
        rows.append([str(d), gam, fm(Emax, 2), str(len(stab)), str(len(uns)), eqs, fm(maxre, 2), att])
        if (d, g) in ((2, 1), (3, 2)):
            for o in out:
                print("check", d, g, np.round(o[0], 5), np.round(o[1], 5), round(o[3], 5), "stable" if o[2] else "unstable",
                      file=__import__("sys").stderr)
hdr = ["$d$", "$(\\gamma_1,\\dots,\\gamma_d)$", "$E_{\\max}$", "Stable", "Unstable", "Stable equilibria",
       "Largest real part", "Attraction level"]
print("| " + " | ".join(hdr) + " |")
print("|" + "|".join(["---"] * len(hdr)) + "|")
for r in rows:
    print("| " + " | ".join(r) + " |")
