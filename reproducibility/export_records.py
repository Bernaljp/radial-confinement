#!/usr/bin/env python
"""Build the per-run summary tables and the data deposit from the four campaign folders.

    python reproducibility/export_records.py RESULTS_DIR [--tables data/summary] [--deposit DIR] [--prefix P]

RESULTS_DIR holds one folder per campaign (factorial, sweeps, capacity, ablation6; with --prefix P, P + campaign),
each with one folder per run (metrics.json, rollouts.npz), as written by scripts/run_grid.py.

--tables  writes one CSV per campaign, one row per run: the run's identity, its configuration and every scalar metric
          (list-valued metrics are split into _0, _1, ...). These tables are small and are kept in the repository; every
          number in the paper's figures and tables is computed from them or from the rollouts.
--deposit writes DIR/records/<campaign>/<run>/ with the run's two files, one tar archive per campaign and SHA256SUMS,
          ready to upload. With --rd-where-alias OLD, a penalty placement rd_where named OLD (an earlier name of
          "frozen") is written as "frozen" in the tables and the deposited metrics.json. Nothing else is changed:
          rollouts.npz is copied byte for byte.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import tarfile

CAMPAIGNS = {"factorial": 1980, "sweeps": 760, "capacity": 480, "ablation6": 420}
ID_KEYS = ("system", "model", "seed", "regime")


def flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        elif isinstance(v, (list, tuple)):
            if all(not isinstance(x, (dict, list, tuple)) for x in v):
                for i, x in enumerate(v):
                    out[f"{key}_{i}"] = x
            else:
                out[key] = json.dumps(v)
        else:
            out[key] = v
    return out


def relabel(rec, alias):
    rd = rec.get("config", {}).get("rd")
    if alias and isinstance(rd, dict) and rd.get("rd_where") == alias:
        rd["rd_where"] = "frozen"
        return True
    return False


def fmt(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return "nan" if math.isnan(v) else repr(v)
    return v


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("results")
    ap.add_argument("--prefix", default="", help="campaign folder prefix, e.g. runs_v14_")
    ap.add_argument("--tables", default=None)
    ap.add_argument("--deposit", default=None)
    ap.add_argument("--rd-where-alias", default=None, help="earlier name of rd_where=frozen in the records")
    args = ap.parse_args()
    if not (args.tables or args.deposit):
        ap.error("give --tables and/or --deposit")

    sums = []
    for camp, expected in CAMPAIGNS.items():
        src = os.path.join(args.results, args.prefix + camp)
        names = sorted(n for n in os.listdir(src) if os.path.isfile(os.path.join(src, n, "metrics.json")))
        if len(names) != expected:
            raise SystemExit(f"{src}: {len(names)} runs, expected {expected}")
        rows, n_relabel = [], 0
        for n in names:
            rec = json.load(open(os.path.join(src, n, "metrics.json")))
            n_relabel += relabel(rec, args.rd_where_alias)
            row = {"run": n, **{k: rec.get(k) for k in ID_KEYS}}
            row.update(flatten(rec.get("config", {}), "config."))
            row.update(flatten(rec.get("metrics", {})))
            rows.append(row)
            if args.deposit:
                dst = os.path.join(args.deposit, "records", camp, n)
                os.makedirs(dst, exist_ok=True)
                with open(os.path.join(dst, "metrics.json"), "w") as f:
                    json.dump(rec, f, indent=2)
                shutil.copyfile(os.path.join(src, n, "rollouts.npz"), os.path.join(dst, "rollouts.npz"))
        if args.tables:
            os.makedirs(args.tables, exist_ok=True)
            cols = list(dict.fromkeys(k for r in rows for k in r))
            with open(os.path.join(args.tables, f"{camp}.csv"), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=cols)
                w.writeheader()
                for r in rows:
                    w.writerow({k: fmt(r.get(k)) for k in cols})
        if args.deposit:
            tar = os.path.join(args.deposit, f"{camp}.tar")
            with tarfile.open(tar, "w") as t:
                t.add(os.path.join(args.deposit, "records", camp), arcname=os.path.join("records", camp))
            sums.append((sha256(tar), os.path.basename(tar)))
        print(f"{camp}: {len(names)} runs, {len(cols) if args.tables else '-'} columns, rd_where relabeled in {n_relabel}")
    if args.deposit:
        with open(os.path.join(args.deposit, "SHA256SUMS"), "w") as f:
            for h, n in sums:
                f.write(f"{h}  {n}\n")


if __name__ == "__main__":
    main()
