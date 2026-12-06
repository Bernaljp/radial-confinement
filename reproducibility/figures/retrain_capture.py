"""Retrain one factorial run exactly as the campaign ran it and save its learned field on a fine 2-d grid (Fig. 4A).

    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python reproducibility/figures/retrain_capture.py S3 rdo_sh ms_cleanT 256 0

The command line reproduces scripts/run_grid.py for the factorial campaign on the CPU (configs/factorial.yaml).
compute_all_metrics is wrapped so that, after the run's metrics are computed, the model is also evaluated on a
151 x 151 grid over [-L, L]^2 (L = 3 by default, or the sixth argument). Output: RADCONF_FIGURES/cache/field_<run>.npz,
read by panel A of Fig. 4 (panels.p5A). If RADCONF_RECORDS is set, the recomputed metrics are compared with the stored
metrics.json and the result is written next to the field (field_<run>.check.json); on the same software stack the
campaign reproduces bit for bit.
Fig. 4A uses the Hopf median pair by the RD + shell in-data field-error ratio (panels.cell5()) for vanilla, RD + shell,
RD + shell, normalized and RD data-derived; make_figures.sh runs the four.
"""
import importlib.util
import json
import os
import sys
import tempfile

import numpy as np
import torch  # noqa: F401  (imported before radconf, as in the campaign)

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))

import radconf.train as tr  # noqa: E402
from radconf.metrics import _field  # noqa: E402

system, model_id, regime, width, seed = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
L = float(sys.argv[6]) if len(sys.argv) > 6 else 3.0
REG = {"ss_noT": (2, "none"), "ss_cleanT": (2, "clean"), "ss_noisyT": (2, "noisy"),
       "ms_noT": (15, "none"), "ms_cleanT": (15, "clean"), "ms_noisyT": (15, "noisy")}
window, teacher = REG[regime]
run = f"{system}__{model_id}__{regime}__h{width}__seed{seed}"
OUT = os.path.join(os.path.abspath(os.environ.get("RADCONF_FIGURES", os.path.join(REPO, "figures_out"))), "cache")
os.makedirs(OUT, exist_ok=True)
out_npz = os.path.join(OUT, f"field_{run}.npz")

orig = tr.compute_all_metrics


def wrapped(model, flags, sysm, data, cfg, device):
    m, art = orig(model, flags, sysm, data, cfg, device)
    g = np.linspace(-L, L, 151)
    gx, gy = np.meshgrid(g, g)
    pts = np.stack([gx.ravel(), gy.ravel()], 1)
    fm = _field(model, pts, device)
    ft = np.stack([sysm.f_np(0, p) for p in pts])
    np.savez(out_npz, grid=g, f_model=fm.reshape(151, 151, 2), f_true=ft.reshape(151, 151, 2),
             train_X=data["train"]["X"][:40])
    return m, art


tr.compute_all_metrics = wrapped
spec = importlib.util.spec_from_file_location("run_one", os.path.join(REPO, "scripts", "run_one.py"))
run_one = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_one)
run_one.train_one_run = tr.train_one_run          # run_one imported the name before the wrap; re-point it

with tempfile.TemporaryDirectory() as tmp:
    out = os.path.join(tmp, run)
    sys.argv = ["run_one.py", "--system", system, "--model", model_id, "--seed", str(seed), "--out", out,
                "--device", "cpu", "--regime", "factorial", "--config", os.path.join(REPO, "configs", "factorial.yaml"),
                "--window", str(window), "--hidden", str(width), "--teacher-mode", teacher, "--teacher-weight", "1.0"]
    if teacher == "noisy":
        sys.argv += ["--teacher-noise", "0.25"]
    run_one.main()
    new = json.load(open(os.path.join(out, "metrics.json")))["metrics"]

records = os.environ.get("RADCONF_RECORDS")
stored_path = os.path.join(records, "factorial", run, "metrics.json") if records else None
if stored_path and os.path.exists(stored_path):
    stored = json.load(open(stored_path))["metrics"]
    keys = ["interp_nrmse", "extrap_space_nrmse", "field_err_interp", "divergence_prob", "cycle_amplitude"]
    diff = {k: (stored.get(k), new.get(k)) for k in keys}
    same = all(stored.get(k) == new.get(k) for k in keys)
    print(run, "IDENTICAL" if same else "DIFFERS", json.dumps(diff))
    with open(out_npz.replace(".npz", ".check.json"), "w") as f:
        json.dump({"run": run, "identical": same, "compared": diff}, f, indent=1)
else:
    print(run, "field written; no stored record to compare with (set RADCONF_RECORDS)")
