#!/usr/bin/env python
"""Retrain one run of a paper campaign from its config and compare it with an archived record.

    python reproducibility/verify_run.py CAMPAIGN NAME [--records DIR | --reference DIR] [--ignore KEY ...] [--keep DIR]

CAMPAIGN is factorial | sweeps | capacity | ablation6 and NAME a run name such as
S3__l1__ss_noT__h64__seed0 (the folder name of its record). The run is rebuilt with scripts/run_grid.py's own job
list, trained on the CPU with one thread (as every campaign was), and its metrics.json and rollouts.npz are compared
with its record: RECORDS/CAMPAIGN/NAME, where RECORDS is --records or the environment variable RADCONF_RECORDS (the
folder of the unpacked data deposit that holds factorial/, sweeps/, capacity/ and ablation6/), or the folder given by
--reference.

Training is deterministic: on the same software stack every metric and every stored rollout must be identical.
Only the wall-clock time and the device name are excluded. With --rd-where-alias OLD, a record whose penalty
placement rd_where is OLD (an earlier name of "frozen") is compared as "frozen". Exit status 0 when identical, 1 otherwise.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile

import numpy as np
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from run_grid import build_specs, RUN_ONE  # noqa: E402

CAMPAIGNS = {"factorial": ("factorial.yaml", "factorial"), "sweeps": ("sweeps.yaml", "sweeps"),
             "capacity": ("capacity.yaml", "netsize"), "ablation6": ("ablation6.yaml", "netsize")}
VOLATILE = {"train_seconds", "device"}


def same(a, b):
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def relabel(cfg, alias):
    rd = cfg.get("rd")
    if alias and isinstance(rd, dict) and rd.get("rd_where") == alias:
        cfg = dict(cfg, rd=dict(rd, rd_where="frozen"))
    return cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("campaign", choices=sorted(CAMPAIGNS))
    ap.add_argument("name")
    ap.add_argument("--records", default=os.environ.get("RADCONF_RECORDS"),
                    help="folder with one subfolder per campaign (default: $RADCONF_RECORDS)")
    ap.add_argument("--reference", default=None, help="the record folder itself (metrics.json, rollouts.npz)")
    ap.add_argument("--ignore", nargs="*", default=[], help="extra metric keys to leave out of the comparison")
    ap.add_argument("--keep", default=None, help="write the new run here instead of a temporary folder")
    ap.add_argument("--rd-where-alias", default=None, help="earlier name of rd_where=frozen in the record")
    args = ap.parse_args()

    cfg_file, only = CAMPAIGNS[args.campaign]
    cfg_path = os.path.join(ROOT, "configs", cfg_file)
    specs = {s["name"]: s for s in build_specs(yaml.safe_load(open(cfg_path)), only)}
    if args.name not in specs:
        sys.exit(f"{args.name} is not a run of the {args.campaign} campaign ({len(specs)} runs)")
    sp = specs[args.name]
    if args.reference:
        ref = args.reference
    elif args.records:
        ref = os.path.join(args.records, args.campaign, args.name)
    else:
        sys.exit("give --records DIR (or set RADCONF_RECORDS) or --reference DIR")
    if not os.path.isfile(os.path.join(ref, "metrics.json")):
        sys.exit(f"no record at {ref}")

    tmp = None
    out = args.keep
    if out is None:
        tmp = tempfile.TemporaryDirectory()
        out = os.path.join(tmp.name, args.name)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    cmd = [sys.executable, RUN_ONE, "--system", sp["system"], "--model", sp["model"], "--seed", str(sp["seed"]),
           "--out", out, "--device", "cpu", "--regime", sp["regime"], "--config", cfg_path, "--force"] + sp["extra"]
    subprocess.run(cmd, env=env, check=True, stdout=subprocess.DEVNULL)

    new = json.load(open(os.path.join(out, "metrics.json")))
    old = json.load(open(os.path.join(ref, "metrics.json")))
    skip = VOLATILE | set(args.ignore)
    diffs = []
    for k in sorted(set(new["metrics"]) | set(old["metrics"])):
        if k in skip:
            continue
        a, b = new["metrics"].get(k), old["metrics"].get(k)
        if not same(a, b):
            diffs.append(f"metric {k}: new {a!r} vs record {b!r}")
    for k in ("system", "model", "seed", "regime"):
        if new.get(k) != old.get(k):
            diffs.append(f"{k}: new {new.get(k)!r} vs record {old.get(k)!r}")
    if not same(new.get("config", {}), relabel(old.get("config", {}), args.rd_where_alias)):
        diffs.append("config differs")
    za, zb = np.load(os.path.join(out, "rollouts.npz")), np.load(os.path.join(ref, "rollouts.npz"))
    if set(za.files) != set(zb.files):
        diffs.append(f"rollout arrays differ: {sorted(set(za.files) ^ set(zb.files))}")
    for k in sorted(set(za.files) & set(zb.files)):
        if not np.array_equal(za[k], zb[k], equal_nan=True):
            diffs.append(f"rollout {k} differs (max abs diff {np.nanmax(np.abs(za[k] - zb[k])):.3g})")

    n_metrics = len([k for k in old["metrics"] if k not in skip])
    if diffs:
        print(f"{args.name}: DIFFERENT ({len(diffs)})")
        for d in diffs:
            print("  " + d)
        sys.exit(1)
    print(f"{args.name}: identical ({n_metrics} metrics, {len(zb.files)} rollout arrays"
          + (f"; ignored {sorted(args.ignore)}" if args.ignore else "") + ")")


if __name__ == "__main__":
    main()
