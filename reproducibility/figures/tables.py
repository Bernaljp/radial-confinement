"""Tables S1 to S9 of the Supplementary Materials, from the records of the four campaigns.

    python reproducibility/figures/tables.py        # -> RADCONF_FIGURES/tables.md (default figures_out/tables.md)

Reads RADCONF_RECORDS (factorial/, sweeps/, ablation6/, capacity/). Each table block starts with its own line
<!-- TABLE:Sk -->. Rollout-derived metrics (post-window temporal error and long-run amplitude) use the same definitions
as the figure library (figlib.py) and are cached in RADCONF_FIGURES/cache/tables_*.pkl; delete the cache after new runs.
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
if not os.environ.get("RADCONF_RECORDS"):
    raise SystemExit("set RADCONF_RECORDS to the folder that holds factorial/, sweeps/, capacity/ and ablation6/")
RES = os.path.abspath(os.environ["RADCONF_RECORDS"])
OUT = os.path.abspath(os.environ.get("RADCONF_FIGURES", os.path.join(REPO, "figures_out")))

CAMP = {"factorial": "factorial", "sweeps": "sweeps", "ablation": "ablation6", "capacity": "capacity"}
CACHE = os.path.join(OUT, "cache")
os.makedirs(CACHE, exist_ok=True)

SYS = {"S1": "linear spiral", "S2": "Van der Pol", "S3": "Hopf", "S4": "double well", "S5": "Lorenz",
       "S7": "random network"}
FACT_SYSTEMS = ["S2", "S3", "S5", "S7"]
LABEL = {"unc": "vanilla", "rdo": "RD as specified", "rdo_sh": "RD + shell", "rdo_shn": "RD + shell, normalized",
         "rdf": "RD data-derived", "l1": "plain inward hinge", "lcol": "weak inward-growth penalty",
         "l3a": "bounded drift", "l3b": "Lipschitz contraction", "rdf_lc": "RD + learned center",
         "l2": "gradient + rotation field"}
MODELS = ["rdo", "rdo_sh", "rdo_shn", "rdf", "l1", "lcol", "l3a", "l3b", "rdf_lc", "l2"]
KEY = ["system", "regime", "width", "seed"]
FROZEN = 0.1


# ---------------------------------------------------------------- loading (definitions as in the figure library)
def parse(run):
    tok = run.split("__")
    rec = {"system": tok[0], "model": tok[1], "regime": "", "width": 64, "seed": 0, "lam": None}
    for t in tok[2:]:
        if t.startswith("seed"):
            rec["seed"] = int(t[4:])
        elif t.startswith("h") and t[1:].isdigit():
            rec["width"] = int(t[1:])
        elif t[:3] in ("ss_", "ms_"):
            rec["regime"] = t
        elif t.startswith("lam"):
            rec["lam"] = float(t[3:])
    return rec


def amplitude(z, system):
    """Long-run amplitude over the truth's (oscillators: median over 6 rollouts of the largest per-coordinate
    standard deviation over the second half; chaotic: mean per-coordinate standard deviation of one long rollout
    after a 30% transient)."""
    if system in ("S1", "S2", "S3", "S4"):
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
    post = z["t_ext"] > float(z["t_train_end"])
    return float(np.nanmean(z["err_vs_time"][post]))


def load(kind, derived=False):
    camp = CAMP[kind]
    cache = os.path.join(CACHE, f"tables_{kind}{'_derived' if derived else ''}.pkl")
    if os.path.exists(cache):
        return pd.read_pickle(cache)
    rows = []
    for f in sorted(glob.glob(os.path.join(RES, camp, "*", "metrics.json"))):
        run = os.path.basename(os.path.dirname(f))
        rec = parse(run)
        rec["run"] = run
        j = json.load(open(f))
        rec.update({k: v for k, v in j["metrics"].items() if isinstance(v, (int, float)) or v is None})
        if derived:
            z = np.load(os.path.join(os.path.dirname(f), "rollouts.npz"))
            rec["e_temp"] = e_temp(z)
            rec["amp"] = amplitude(z, rec["system"])
        rows.append(rec)
    df = pd.DataFrame(rows)
    if df.empty:
        if os.environ.get("RADCONF_ALLOW_PARTIAL"):
            return None
        raise SystemExit(f"no finished runs in {camp}; run tables.py after the campaign finishes "
                         "(or set RADCONF_ALLOW_PARTIAL=1 to skip missing campaigns while testing)")
    df.to_pickle(cache)
    return df


def ndirs(kind):
    return len([d for d in glob.glob(os.path.join(RES, CAMP[kind], "*")) if os.path.isdir(d)])


# ---------------------------------------------------------------- formatting
def fmt(x):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n/a"
    if not np.isfinite(x):
        return "inf"
    a = abs(x)
    if a == 0:
        return "0"
    if a < 0.1:
        t = f"{x:.2g}"
    elif a < 10:
        t = f"{x:.2f}"
    elif a < 100:
        t = f"{x:.1f}"
    else:
        t = f"{x:.0f}"
    return t.replace("-", "\u2212")


def kfmt(x):
    """Constants: integers as integers, otherwise four significant digits."""
    x = float(x)
    return str(int(round(x))) if abs(x - round(x)) < 1e-9 else f"{x:.4g}"


def signed(x):
    """Signed change with a true minus sign; exact zeros as 0."""
    if x == 0 or abs(x) < 1e-12:
        return "0"
    return ("+" if x > 0 else "\u2212") + fmt(abs(x))


def ratio_cell(r):
    r = np.asarray(r, float)
    r = r[~np.isnan(r)]
    if len(r) == 0:
        return "n/a"
    return f"{fmt(float(np.median(r)))} ({int(np.sum(r < 1))}/{len(r)})"


def paired(df, metric, model, base="unc"):
    b = df[df.model == base].set_index(KEY)[metric]
    d = df[df.model == model].set_index(KEY)[metric]
    return (d / b.reindex(d.index)).values


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


# ---------------------------------------------------------------- S1: systems, data and regions (data only)
def systems_table(seeds):
    from radconf.systems import get_system, generate_data
    cfgd = {"n_train": 200, "n_val": 50, "n_interp": 50, "n_extrap": 50}
    ic = {"S1": "ball, radius 2", "S2": "ball, radius 3", "S3": "ball, radius 1.4", "S4": "ball, radius 1.8",
          "S5": "attractor pool (16,000 states)", "S7": "attractor pool (1,920 states)"}
    steps = {"S1": "1,500 (ablation)", "S2": "1,500", "S3": "1,500", "S4": "1,500 (ablation)",
             "S5": "2,500 (factorial, sweeps); 1,500", "S7": "1,500 (factorial, sweeps); 2,000"}
    act = {"S1": "tanh", "S2": "tanh", "S3": "tanh", "S4": "tanh",
           "S5": "ReLU (factorial, sweeps); tanh", "S7": "tanh"}
    rows = []
    for s in ["S2", "S3", "S5", "S7", "S1", "S4"]:
        sy = get_system(s)
        mx = [float(np.linalg.norm(generate_data(sy, cfgd, seed=sd)["train"]["X"].reshape(-1, sy.n), axis=1).max())
              for sd in seeds]
        lo, hi = fmt(min(mx)), fmt(max(mx))
        m = sy.meta
        rows.append([SYS[s], sy.n, kfmt(m["dt"]), kfmt(m["T_train"]), ic[s], lo if lo == hi else f"{lo} to {hi}",
                     f"[{kfmt(m['R_far_lo'])}, {kfmt(m['R_far_hi'])}]", kfmt(m["T_long"]), steps[s], act[s]])
    return ("<!-- TABLE:S1 -->\n**Table S1. Systems, data and regions.** $n$: dimension; $\\Delta t$: sampling and "
            "integration step; $T_{\\mathrm{train}}$: length of every training and test trajectory (temporal "
            "extrapolation runs to $3T_{\\mathrm{train}}$). In-distribution initial states are uniform in volume in the "
            "ball (radius $R_{\\mathrm{op}}$) or drawn from a pool of attractor states (Methods M4). Largest training "
            "norm: the largest distance from the origin of a training state, over " + f"seeds {seeds[0]} to {seeds[-1]}" +
            "; for Van der Pol and Lorenz the far shell begins just inside this edge of the data. Far shell: distant "
            "initial states and far-field evaluation states, about the origin. $T_{\\mathrm{long}}$: horizon of the "
            "long rollouts. Steps and activation: factorial and sweeps; then ablation and capacity where they differ. "
            "The linear spiral and the double well enter only the six-system ablation.\n\n"
            + table(["System", "$n$", "$\\Delta t$", "$T_{\\mathrm{train}}$", "In-distribution initial states",
                     "Largest training norm", "Far shell", "$T_{\\mathrm{long}}$", "Training steps", "Activation"], rows))


# ---------------------------------------------------------------- S2: settings checklist
def settings_table(df):
    seeds = sorted(df.seed.unique().tolist())
    npairs = 6 * 2 * len(seeds)
    pairing = ("same data, initial weights (plain-perceptron fields) and minibatch order; minibatches and "
               "penalty samples from separate generators seeded from the run seed; checked by per-run hashes")
    rows = [
        ["Vector field", "perceptron, 2 hidden layers, width 64 or 256 (capacity: 16 to 256), linear read-out, PyTorch "
                         "default initialization"],
        ["Activation", "tanh; ReLU for every Lorenz model in the factorial and the sweeps, and for the Lipschitz contraction"],
        ["Integrator, model", "fixed-step fourth-order Runge-Kutta (3/8 rule) at $\\Delta t$; back-propagation through "
                              "the solver steps"],
        ["Integrator, truth", "classical fourth-order Runge-Kutta in double precision at $\\Delta t$"],
        ["Data per run", "200 training, 50 in-distribution test and 50 distant test trajectories of length "
                         "$T_{\\mathrm{train}}$, drawn from the run seed; no observation noise; no validation-based "
                         "early stopping or model selection"],
        ["Prediction loss", "64 segments of $W=2$ (single-step) or $W=15$ (multi-step) states per step; mean squared "
                            "error over segments, time points and coordinates"],
        ["Derivative supervision", "none, clean, or noisy (Gaussian, 0.25 times the root mean square of the true "
                                   "velocity); weight 1"],
        ["Penalty weight", "$\\lambda(s)=\\lambda\\min\\{1,s/(0.3S)\\}$, $\\lambda=1$ (sweep: 0.01, 0.1, 1, 10)"],
        ["Penalty samples", "256 fresh states per step, uniform direction, radius uniform in the shell; never labeled"],
        ["Optimizer", "Adam, learning rate $10^{-3}$ (constant), gradient-norm clipping at 1"],
        ["Steps $S$", "1,500; Lorenz 2,500 (factorial, sweeps); random network 2,000 (ablation, capacity)"],
        ["Non-finite loss", "step skipped; training stops after 20 consecutive non-finite steps"],
        ["Seeds", f"{', '.join(str(v) for v in seeds)}; each seed draws its own data and initialization"],
        ["Pairing", pairing],
        ["Pairs per system", f"{npairs} (6 regimes, 2 widths, {len(seeds)} seeds)"],
        ["Interpolation", "50 in-distribution initial states, horizon $T_{\\mathrm{train}}$, NRMSE"],
        ["Spatial extrapolation", "50 distant initial states on the far shell, horizon $T_{\\mathrm{train}}$, NRMSE"],
        ["Temporal extrapolation", "30 in-distribution initial states to $3T_{\\mathrm{train}}$; mean per-time NRMSE "
                                   "over $(T_{\\mathrm{train}},3T_{\\mathrm{train}}]$"],
        ["Divergence", "36 long rollouts (24 distant, 12 in-distribution, fixed per system) to $T_{\\mathrm{long}}$ at "
                       "step $2\\Delta t$; diverged if not finite or norm above $10^4$"],
        ["Field error", "root mean square of $\\lVert f_\\theta-F\\rVert$ over 400 in-distribution and over 400 "
                        "far-shell states"],
        ["Inward fraction", "fraction of the 400 far-shell states with $x^\\top f_\\theta\\le0$"],
        ["Frozen run", "long-run amplitude below 0.1 of the truth's"],
        ["Long-run distribution", "one-dimensional Wasserstein distance per coordinate after a 30% transient, averaged "
                                  "over coordinates (Lorenz, random network)"],
        ["Hardware", "CPU, one thread per run, 128-core workstation"],
    ]
    return ("<!-- TABLE:S2 -->\n**Table S2. Training and evaluation settings.** Details in Methods M4 to M8; per-system "
            "values in Table S1.\n\n" + table(["Setting", "Value"], rows))


# ---------------------------------------------------------------- S3, S4: constants (data only)
def constants_tables(seeds):
    import torch
    from radconf.systems import get_system, generate_data
    from radconf.radial_dominance import oracle_constants, data_constants, bound_radius
    cfgd = {"n_train": 200, "n_val": 50, "n_interp": 50, "n_extrap": 50}
    rows3, rows4 = [], []
    for s in FACT_SYSTEMS:
        system = get_system(s)
        K = oracle_constants(s)
        dr_star, viol, Rd, nu, Cs, Ds, cent = [], [], [], [], [], [], []
        for seed in seeds:
            data = generate_data(system, cfgd, seed=seed)
            X = data["train"]["X"]
            flat = X.reshape(-1, system.n)
            if K is not None:
                dr_star.append(float(np.linalg.norm(flat - np.asarray(K["x0"]), axis=1).max()))
            Kd = data_constants(X, float(data["dt"]))
            Rd.append(Kd["R_data"]); nu.append(Kd["rate_scale"]); Cs.append(Kd["C"]); Ds.append(Kd["D"])
            cent.append(np.asarray(Kd["x0"]))
            y = flat - np.asarray(Kd["x0"])
            with torch.no_grad():
                Ft = system.f_torch(torch.as_tensor(flat, dtype=torch.float64)).numpy()
            r = np.linalg.norm(y, axis=1)
            res = (y * Ft).sum(1) - (-Kd["C"] * r ** 2 + Kd["D"] * r)
            viol.append(float(np.mean(res > 0)))
        rng_ = lambda v, f=fmt: f(min(v)) if f(min(v)) == f(max(v)) else f"{f(min(v))} to {f(max(v))}"
        if K is not None:
            Rs = bound_radius(K)
            Rop = system.meta["R_op"]
            shell = [0.3 * Rop, max(system.meta["R_far_hi"], 2 * Rs)]
            x0 = "origin" if not np.any(K["x0"]) else "(" + ", ".join(kfmt(v) for v in K["x0"]) + ")"
            rows3.append([SYS[s], x0, kfmt(K["C"]), kfmt(K["q"]), kfmt(K["D"]), kfmt(K["p"]), kfmt(K["E"]),
                          kfmt(Rs) + (" (equality)" if s == "S3" else ""), f"[{kfmt(shell[0])}, {kfmt(shell[1])}]",
                          kfmt(Rop), rng_(dr_star)])
        else:
            rows3.append([SYS[s], "none", "", "", "", "", "", "", "", "", ""])
        cent = np.array(cent)
        if np.linalg.norm(cent.mean(0)) < 0.1 * np.mean(Rd):
            cstr = "near the origin"
        else:
            cstr = "(" + ", ".join(rng_(list(cent[:, j])) for j in range(min(3, cent.shape[1]))) + ")"
        rows4.append([SYS[s], cstr, rng_(Rd), rng_(nu), rng_(Cs), rng_(Ds),
                      f"[{rng_([0.5 * v for v in Rd])}, {rng_([3 * v for v in Rd])}]",
                      rng_([100 * v for v in viol], lambda x: f"{x:.1f}") + "%"])
    seedtxt = f"seeds {seeds[0]} to {seeds[-1]}"
    s3 = ("<!-- TABLE:S3 -->\n**Table S3. Analytic radial-dominance constants.** Constants of inequality (1) derived from "
          "the true fields (Methods M2; Appendix B), with $R_0=0$. $R^{\\text{*}}$: largest zero of $-Cr^q+Dr^p+E$. "
          "Shell: radii sampled by RD + shell and RD + shell, normalized, $[0.3R_{\\mathrm{op}},\\max(R_{\\mathrm{far}}^{\\mathrm{hi}},2R^{\\text{*}})]$ "
          "about the center, with $R_{\\mathrm{op}}$ also the reference radius of the normalized residual. Last column: "
          f"largest distance of a training state from the center ({seedtxt}). Van der Pol admits no quadratic "
          "certificate (Appendix C), so the analytic variants were not run for it.\n\n"
          + table(["System", "Center $x^{\\text{*}}$", "$C$", "$q$", "$D$", "$p$", "$E$", "$R^{\\text{*}}$",
                   "Shell", "$R_{\\mathrm{op}}$", "Data radius about $x^{\\text{*}}$"], rows3))
    s4 = ("<!-- TABLE:S4 -->\n**Table S4. Data-derived constants and how often the true field violates them.** Computed "
          "from the training trajectories of each run alone (Methods M6): centroid $c_0$ of all training states, "
          "$R_{\\mathrm{data}}=\\max\\lVert x-c_0\\rVert$, rate $\\nu$ = median finite-difference speed over "
          "$R_{\\mathrm{data}}$, $C=0.1\\nu$, $D=1.5\\,C R_{\\mathrm{data}}$, $q=2$, $p=1$, $E=0$; the penalty is "
          "evaluated on the shell $[0.5,3]R_{\\mathrm{data}}$ about $c_0$. Ranges over " + seedtxt + ". Last column: "
          "fraction of training states at which the true field gives a positive residual, that is, violates the "
          "data-derived inequality; these constants are a prior, not a certificate.\n\n"
          + table(["System", "Centroid $c_0$", "$R_{\\mathrm{data}}$", "$\\nu$", "$C$", "$D$", "Shell",
                   "True field violates"], rows4))
    return s3, s4


# ---------------------------------------------------------------- S5, S6: factorial summary
def frozen(d):
    k, m = int((d.amp < FROZEN).sum()), int(d.amp.isna().sum())
    return f"{k}" + (f" (+{m} not finite)" if m else "")


def factorial_tables(df):
    n_seeds = df.seed.nunique()
    npairs = 6 * 2 * n_seeds
    rows5, rows6 = [], []
    for s in FACT_SYSTEMS:
        d = df[df.system == s]
        base = d[d.model == "unc"]
        rows6.append([SYS[s], "vanilla", "", "", fmt(base.divergence_prob.mean()), frozen(base), "", ""])
        for m in MODELS:
            if m not in set(d.model):
                continue
            rows5.append([SYS[s], LABEL[m], ratio_cell(paired(d, "interp_nrmse", m)),
                          ratio_cell(paired(d, "extrap_space_nrmse", m)), ratio_cell(paired(d, "e_temp", m))])
            dm = d[d.model == m]
            w1 = ratio_cell(paired(d, "lorenz_wasserstein_mean", m)) if s in ("S5", "S7") else ""
            rr = dm.radius_ratio.dropna() if "radius_ratio" in dm else pd.Series(dtype=float)
            rows6.append([SYS[s], LABEL[m], ratio_cell(paired(d, "field_err_interp", m)),
                          ratio_cell(paired(d, "field_err_far", m)), fmt(dm.divergence_prob.mean()),
                          frozen(dm), w1,
                          f"{fmt(float(rr.median()))} (max {fmt(float(rr.max()))})" if len(rr) else ""])
    pre = (f"Paired ratios model / vanilla over the {npairs} pairs of each system (6 training regimes, widths 64 and 256, "
           f"{n_seeds} seeds): median (pairs in which the model is better / pairs). Lower is better; an infinite "
           "error counts as worse; pairs with an undefined ratio are dropped.")
    s5 = ("<!-- TABLE:S5 -->\n**Table S5. Factorial results: trajectory accuracy.** " + pre + " Interpolation and spatial "
          "extrapolation: NRMSE over the training horizon from in-distribution and distant initial states; temporal "
          "extrapolation: mean per-time NRMSE over $(T_{\\mathrm{train}},3T_{\\mathrm{train}}]$ (Methods M8).\n\n"
          + table(["System", "Model", "Interpolation", "Spatial extrapolation", "Temporal extrapolation"], rows5))
    s6 = ("<!-- TABLE:S6 -->\n**Table S6. Factorial results: vector field and long-run dynamics.** " + pre + " Field error "
          "in the data region and on the far shell (Methods M8). Divergence: mean over runs of the fraction of 36 long "
          "rollouts that diverge. Frozen: runs whose long-run amplitude is below 10% of the truth's (runs whose long "
          "rollout was not finite are listed separately). Long-run distribution: Wasserstein distance between model "
          "and truth (chaotic systems). Radius ratio: measured long-run radius over the certified radius, median and "
          "maximum over runs (architectures confined by construction).\n\n"
          + table(["System", "Model", "Field error, in data", "Field error, far", "Divergence", "Frozen",
                   "Long-run distribution", "Radius ratio"], rows6))
    return s5, s6


# ---------------------------------------------------------------- S7: six-term ablation
def ablation_table(da):
    terms = [("inward", "sabl_no_inward"), ("growth", "sabl_no_growth"), ("angle", "sabl_no_convex"),
             ("tangential", "sabl_no_rotational"), ("damping", "sabl_no_damping"), ("forcing", "sabl_no_forcing")]
    rows = []
    for s in ["S1", "S4", "S3", "S7", "S2", "S5"]:
        d = da[da.system == s]
        base = d[d.model == "sabl_all"].set_index(["width", "seed"]).extrap_space_nrmse
        row = [SYS[s], fmt(float(base.mean()))]
        for _, m in terms:
            v = d[d.model == m].set_index(["width", "seed"]).extrap_space_nrmse
            diff = (v - base.reindex(v.index)).dropna()
            row.append(f"{signed(float(diff.mean()))} ({int((diff > 0).sum())}/{len(diff)})")
        rows.append(row)
    n = da.seed.nunique() * 2
    return ("<!-- TABLE:S7 -->\n**Table S7. Six-system ablation of the six theorem-derived penalty terms.** Spatial-"
            "extrapolation NRMSE with all six terms (mean over " + str(n) + " runs: widths 64 and 256, "
            + str(da.seed.nunique()) + " seeds; multi-step training without derivative supervision; tanh networks), and "
            "the change when one term is removed: mean difference (runs in which removing the term increased the error / "
            "runs), paired by width and seed (Methods M9). Systems ordered as in the main text: the true field points "
            "inward far from the center for the first four.\n\n"
            + table(["System", "All six terms", "Without inward", "Without growth", "Without angle",
                     "Without tangential", "Without damping", "Without forcing"], rows))


# ---------------------------------------------------------------- S8: constant sensitivity
def sensitivity_table(dsw, dfa):
    sens = dsw[dsw.model.str.startswith("rdf_c")].copy()
    base = dfa[dfa.model == "unc"].set_index(KEY)
    rows = []
    for c in ["003", "010", "030"]:
        for k in ["10", "15", "20"]:
            m = f"rdf_c{c}_k{k}"
            row = [f"{int(c) / 100:g}", f"{int(k) / 10:g}"]
            for s in FACT_SYSTEMS:
                d = sens[(sens.model == m) & (sens.system == s)].set_index(KEY)
                rs = (d.extrap_space_nrmse / base.extrap_space_nrmse.reindex(d.index)).values
                ri = (d.interp_nrmse / base.interp_nrmse.reindex(d.index)).values
                row.append(f"{ratio_cell(rs)}; {ratio_cell(ri)}")
            rows.append(row)
    npair = sens.groupby(["model", "system"]).size().max()
    return ("<!-- TABLE:S8 -->\n**Table S8. Sensitivity of RD data-derived to its two constants.** $C=c\\,\\nu$ and "
            "$D=\\kappa\\,C R_{\\mathrm{data}}$, so $c$ sets the demanded inward rate and $\\kappa$ the radius beyond which "
            "the inequality binds; the default is $c=0.1$, $\\kappa=1.5$. Median paired ratio to vanilla (pairs better / "
            f"pairs; {npair} pairs per cell: single-step with clean derivatives and multi-step without derivatives, width "
            "256), for spatial extrapolation; then interpolation.\n\n"
            + table(["$c$", "$\\kappa$"] + [SYS[s] for s in FACT_SYSTEMS], rows))


# ---------------------------------------------------------------- S9: campaigns
def campaign_table(dfa, dsw, dab, dca):
    lam = dsw[dsw.lam.notna()]
    sens = dsw[dsw.model.str.startswith("rdf_c")]
    seeds = lambda d: f"{d.seed.min()} to {d.seed.max()}"
    rows = [
        ["Factorial", "Van der Pol, Hopf, Lorenz, random network",
         f"{dfa.model.nunique()} models ({'; '.join(LABEL[m] for m in ['unc'] + [m for m in MODELS if m in set(dfa.model)])}); "
         "analytic RD variants not for Van der Pol", "6 regimes; widths 64, 256", seeds(dfa), len(dfa), ndirs("factorial")],
        ["Penalty weight", "the four systems", "RD + shell; RD + shell, normalized; RD data-derived (Van der Pol: RD "
         "data-derived only); $\\lambda\\in\\{0.01,0.1,1,10\\}$", "2 regimes; width 256", seeds(lam), len(lam), None],
        ["Constant sensitivity", "the four systems", "RD data-derived, $c\\in\\{0.03,0.1,0.3\\}$, $\\kappa\\in\\{1,1.5,2\\}$",
         "2 regimes; width 256", seeds(sens), len(sens), None],
        ["Six-system ablation", "linear spiral, double well, Hopf, random network, Van der Pol, Lorenz",
         "six-term penalty and its six leave-one-out variants", "multi-step, no derivatives; widths 64, 256",
         seeds(dab), len(dab), ndirs("ablation")],
        ["Capacity", "Hopf, Lorenz, random network", "vanilla, weak inward-growth penalty, plain inward hinge, bounded drift",
         "multi-step, no derivatives; widths 16 to 256 (8)", seeds(dca), len(dca), ndirs("capacity")],
    ]
    out = []
    for r in rows:
        done, folders = r[5], r[6]
        out.append(r[:5] + [str(done) if folders is None or folders == done else f"{done} of {folders}"])
    nsw = ndirs("sweeps")
    note = "" if nsw == len(lam) + len(sens) else f" The two sweeps share one folder with {nsw} run folders."
    return ("<!-- TABLE:S9 -->\n**Table S9. Campaigns.** Every run is one system, one model, one training regime, one width "
            "and one seed (Methods M7, M9). Runs: completed runs, each with its metrics and stored rollouts." + note + "\n\n"
            + table(["Campaign", "Systems", "Models", "Regimes and widths", "Seeds", "Runs"], out))


def main():
    dfa = load("factorial", derived=True)
    dfa = dfa[dfa.system.isin(FACT_SYSTEMS)]
    dsw = load("sweeps")
    dab = load("ablation")
    dca = load("capacity")
    seeds = sorted(dfa.seed.unique().tolist())
    blocks = [systems_table(seeds), settings_table(dfa)] + list(constants_tables(seeds))
    blocks += list(factorial_tables(dfa))
    blocks.append(ablation_table(dab) if dab is not None else "<!-- TABLE:S7 -->\n(six-system ablation not finished)")
    blocks.append(sensitivity_table(dsw, dfa) if dsw is not None else "<!-- TABLE:S8 -->\n(sweeps not finished)")
    if any(d is None for d in (dsw, dab, dca)):
        blocks.append("<!-- TABLE:S9 -->\n(campaigns not finished)")
    else:
        blocks.append(campaign_table(dfa, dsw, dab, dca))
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "tables.md")
    with open(path, "w") as f:
        f.write("<!-- generated by reproducibility/figures/tables.py; do not edit by hand -->\n\n")
        f.write("\n\n".join(blocks) + "\n")
    print("wrote", path, "| factorial runs", len(dfa), "| seeds", seeds,
          "| PARTIAL" if any(d is None for d in (dsw, dab, dca)) else "")


if __name__ == "__main__":
    main()
