"""Retrain one Lorenz factorial run exactly and save the trained model, for Fig. 2 (panels B and C).

    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python reproducibility/figures/capture_models.py unc ms_noisyT 256 3

Same command line as retrain_capture.py (which reproduces scripts/run_grid.py for the factorial on the CPU), but
instead of a 2-d field grid it saves, to RADCONF_FIGURES/fig2/models/<run>.pt: the state_dict, the architecture, the
RD center and constants (RD data-derived), the training states, the distant test starts, and the 36 starts of the
long "divergence" rollout (captured from the rollout call inside compute_all_metrics). If RADCONF_RECORDS is set, the
recomputed metrics are compared with the stored metrics.json (<run>.check.json next to the model).
Fig. 2 uses all 120 Lorenz factorial models of vanilla and RD data-derived (60 each): the averaged fields of panel B
and, among them, the models of panel C (make_figures.sh runs the 120).
"""
import importlib.util
import json
import os
import sys
import tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))

import radconf.metrics as M  # noqa: E402
import radconf.train as tr  # noqa: E402

model_id, regime, width, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
REG = {"ss_noT": (2, "none"), "ss_cleanT": (2, "clean"), "ss_noisyT": (2, "noisy"),
       "ms_noT": (15, "none"), "ms_cleanT": (15, "clean"), "ms_noisyT": (15, "noisy")}
window, teacher = REG[regime]
run = f"S5__{model_id}__{regime}__h{width}__seed{seed}"
OUT = os.path.join(os.path.abspath(os.environ.get("RADCONF_FIGURES", os.path.join(REPO, "figures_out"))), "fig2", "models")
os.makedirs(OUT, exist_ok=True)

CALLS = []
_orig_rollout = M.rollout


def rec_rollout(model, x0_np, t_np, device):
    CALLS.append((np.array(x0_np, dtype=np.float64), np.array(t_np, dtype=np.float64)))
    return _orig_rollout(model, x0_np, t_np, device)


M.rollout = rec_rollout
_orig_metrics = tr.compute_all_metrics


def wrapped(model, flags, sysm, data, cfg, device):
    m, art = _orig_metrics(model, flags, sysm, data, cfg, device)
    dt2 = 2 * float(sysm.meta["dt"])
    longs = [x0 for x0, t in CALLS if len(t) > 2 and abs(t[1] - t[0] - dt2) < 1e-9
             and abs(t[-1] - float(sysm.meta["T_long"])) < 1e-6 and len(x0) == 36]
    assert len(longs) == 1, [(len(x0), len(t)) for x0, t in CALLS]
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    payload = dict(run=run, model_id=model_id, regime=regime, width=width, seed=seed,
                   cls=type(model).__name__, state_dict=sd,
                   hidden=width, depth=2,
                   activation=type(model.net.net[1]).__name__.lower(),   # Lorenz: ReLU (config system_overrides.S5)
                   center=(model.c.detach().cpu().numpy().astype(np.float64) if hasattr(model, "c") else None),
                   K=(dict(model.K) if hasattr(model, "K") else None),
                   train_X=np.asarray(data["train"]["X"], dtype=np.float64),
                   extrap_x0=np.asarray(data["extrap_test"]["x0"], dtype=np.float64),
                   long_x0=longs[0], dt=float(sysm.meta["dt"]), meta=dict(sysm.meta))
    torch.save(payload, os.path.join(OUT, f"{run}.pt"))
    return m, art


tr.compute_all_metrics = wrapped
spec = importlib.util.spec_from_file_location("run_one", os.path.join(REPO, "scripts", "run_one.py"))
run_one = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_one)
run_one.train_one_run = tr.train_one_run          # run_one imported the name before the wrap; re-point it

with tempfile.TemporaryDirectory() as tmp:
    out = os.path.join(tmp, run)
    sys.argv = ["run_one.py", "--system", "S5", "--model", model_id, "--seed", str(seed), "--out", out,
                "--device", "cpu", "--regime", "factorial",
                "--config", os.path.join(REPO, "configs", "factorial.yaml"),
                "--window", str(window), "--hidden", str(width), "--teacher-mode", teacher, "--teacher-weight", "1.0"]
    if teacher == "noisy":
        sys.argv += ["--teacher-noise", "0.25"]
    run_one.main()
    new = json.load(open(os.path.join(out, "metrics.json")))["metrics"]
records = os.environ.get("RADCONF_RECORDS")
stored_path = os.path.join(records, "factorial", run, "metrics.json") if records else None
if stored_path and os.path.exists(stored_path):
    stored = json.load(open(stored_path))["metrics"]
    keys = ["interp_nrmse", "extrap_space_nrmse", "field_err_interp", "field_err_far", "divergence_prob",
            "radial_mean_far", "mb_hash", "init_hash"]
    diff = {k: (stored.get(k), new.get(k)) for k in keys}
    same = all(stored.get(k) == new.get(k) for k in keys)
    print(run, "IDENTICAL" if same else "DIFFERS", json.dumps(diff))
    with open(os.path.join(OUT, f"{run}.check.json"), "w") as f:
        json.dump({"run": run, "identical": same, "compared": diff}, f, indent=1)
else:
    print(run, "model written; no stored record to compare with (set RADCONF_RECORDS)")
