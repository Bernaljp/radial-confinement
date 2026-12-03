#!/usr/bin/env python
"""Enumerate and run the experiment grid concurrently as isolated subprocesses.

Each run is a separate `run_one.py` invocation (crash-isolated, idempotent). On CUDA,
runs are packed onto the GPU(s) with the most free memory, sized to available headroom
so we never disrupt an existing job; on CPU, one thread per worker.
"""
from __future__ import annotations
import argparse
import concurrent.futures as cf
import os
import subprocess
import sys
import threading

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CFG = os.path.join(HERE, "..", "configs", "experiment.yaml")
RUN_ONE = os.path.join(HERE, "run_one.py")
DEFAULT_RUNS = os.path.join(HERE, "..", "results", "runs")


def safe(s):
    return s.replace(":", "_")


def build_specs(cfg, only):
    specs = []
    g = cfg.get("grid", {"systems": [], "models": [], "seeds": []})
    if only in (None, "all", "core"):
        for s in g["systems"]:
            for m in g["models"]:
                for seed in g["seeds"]:
                    name = f"{safe(s)}__{m}__seed{seed}"
                    specs.append(dict(system=s, model=m, seed=seed, regime="core", name=name, extra=[]))
    ex = cfg.get("extras", {})
    if only in (None, "all", "noise") and "noise" in ex:
        e = ex["noise"]
        for s in e["systems"]:
            for m in e["models"]:
                for sig in e["sigmas"]:
                    for seed in e["seeds"]:
                        name = f"{safe(s)}__{m}__noise{sig}__seed{seed}"
                        specs.append(dict(system=s, model=m, seed=seed, regime="noise", name=name,
                                          extra=["--noise", str(sig)]))
    if only in (None, "all", "data_frac") and "data_frac" in ex:
        e = ex["data_frac"]
        for s in e["systems"]:
            for m in e["models"]:
                for fr in e["fracs"]:
                    for seed in e["seeds"]:
                        name = f"{safe(s)}__{m}__frac{fr}__seed{seed}"
                        specs.append(dict(system=s, model=m, seed=seed, regime="data_frac", name=name,
                                          extra=["--data-frac", str(fr)]))
    if only in (None, "all", "ablation") and "ablation" in ex:
        e = ex["ablation"]
        s = e["system"]
        for m in e["models"]:
            for lam in e["lambdas"]:
                for rf in e["r_fars"]:
                    for seed in e["seeds"]:
                        name = f"{safe(s)}__{m}__lam{lam}__rf{rf}__seed{seed}"
                        specs.append(dict(system=s, model=m, seed=seed, regime="ablation", name=name,
                                          extra=["--lambda-max", str(lam), "--r-far", str(rf)]))
    if only in (None, "all", "window") and "window" in ex:
        e = ex["window"]
        for s in e["systems"]:
            for m in e["models"]:
                for wv in e["windows"]:
                    for seed in e["seeds"]:
                        name = f"{safe(s)}__{m}__win{wv}__seed{seed}"
                        specs.append(dict(system=s, model=m, seed=seed, regime="window", name=name,
                                          extra=["--window", str(wv)]))
    if only in (None, "all", "datasize") and "datasize" in ex:
        e = ex["datasize"]
        for s in e["systems"]:
            for m in e["models"]:
                for nt in e["ntrains"]:
                    for seed in e["seeds"]:
                        name = f"{safe(s)}__{m}__nt{nt}__seed{seed}"
                        specs.append(dict(system=s, model=m, seed=seed, regime="datasize", name=name,
                                          extra=["--n-train", str(nt)]))
    if only in (None, "all", "netsize") and "netsize" in ex:
        e = ex["netsize"]
        for s in e["systems"]:
            for m in e["models"]:
                for h in e["hiddens"]:
                    for seed in e["seeds"]:
                        name = f"{safe(s)}__{m}__h{h}__seed{seed}"
                        specs.append(dict(system=s, model=m, seed=seed, regime="netsize", name=name,
                                          extra=["--hidden", str(h)]))
    # full factorial: systems x regimes x hiddens x models x seeds
    # (regime = a (window, teacher_mode) pair; see configs/experiment_factorial.yaml)
    if only in (None, "all", "factorial") and "factorial" in cfg:
        fc = cfg["factorial"]
        tw = fc.get("teacher_weight", 1.0)
        tn = fc.get("teacher_noise", 0.25)
        for s in fc["systems"]:
            for reg in fc["regimes"]:
                for h in fc["hiddens"]:
                    for m in fc["models"]:
                        for seed in fc["seeds"]:
                            extra = ["--window", str(reg["window"]), "--hidden", str(h),
                                     "--teacher-mode", str(reg["teacher_mode"]),
                                     "--teacher-weight", str(tw)]
                            if reg["teacher_mode"] == "noisy":
                                extra += ["--teacher-noise", str(tn)]
                            if f"{s}:{m}" in set(fc.get("skip", [])):
                                continue
                            name = f"{safe(s)}__{m}__{reg['name']}__h{h}__seed{seed}"
                            specs.append(dict(system=s, model=m, seed=seed, regime="factorial",
                                              name=name, extra=extra))
    # generic sweeps: each block crosses systems x models x regimes x hiddens x lambdas x seeds
    if only in (None, "all", "sweeps") and "sweeps" in cfg:
        for blk in cfg["sweeps"]:
            skip = set(blk.get("skip", []))
            tw = blk.get("teacher_weight", 1.0)
            tn = blk.get("teacher_noise", 0.25)
            for s in blk["systems"]:
                for reg in blk["regimes"]:
                    for h in blk["hiddens"]:
                        for m in blk["models"]:
                            if f"{s}:{m}" in skip:
                                continue
                            for lam in blk.get("lambdas", [None]):
                                for seed in blk["seeds"]:
                                    extra = ["--window", str(reg["window"]), "--hidden", str(h),
                                             "--teacher-mode", str(reg["teacher_mode"]),
                                             "--teacher-weight", str(tw)]
                                    if reg["teacher_mode"] == "noisy":
                                        extra += ["--teacher-noise", str(tn)]
                                    tag = ""
                                    if lam is not None:
                                        extra += ["--lambda-max", str(lam)]
                                        tag = f"__lam{lam}"
                                    name = (f"{safe(s)}__{m}__{reg['name']}__h{h}{tag}__seed{seed}")
                                    specs.append(dict(system=s, model=m, seed=seed,
                                                      regime=blk.get("name", "sweep"),
                                                      name=name, extra=extra))
    return specs


def gpu_plan(requested_workers, per_run_mb=1400, frac=0.7, cap_per_gpu=16):
    """Return (list_of_gpu_ids_expanded_by_capacity). Empty -> no usable GPU."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.free,utilization.gpu",
             "--format=csv,noheader,nounits"], text=True)
    except Exception:
        return []
    slots = []
    for line in out.strip().splitlines():
        idx, free, util = [x.strip() for x in line.split(",")]
        cap = min(cap_per_gpu, int(frac * float(free) / per_run_mb))
        slots += [idx] * max(0, cap)
    if requested_workers:
        slots = slots[:requested_workers]
    return slots


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=DEFAULT_CFG)
    ap.add_argument("--runs-dir", default=DEFAULT_RUNS)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--workers", type=int, default=0, help="0 = auto")
    ap.add_argument("--only", default="all",
                    help="all|core|noise|data_frac|ablation|window|datasize|netsize|factorial|sweeps")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--limit", type=int, default=0, help="run at most N specs (testing)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    specs = build_specs(cfg, args.only)
    if args.limit:
        specs = specs[: args.limit]

    # decide device + worker packing
    use_cuda = args.device in ("cuda", "auto") and len(gpu_plan(0)) > 0
    if use_cuda:
        gpu_slots = gpu_plan(args.workers or None)
        if not gpu_slots:
            gpu_slots = ["0"]  # fallback single
        workers = len(gpu_slots)
        device = "cuda"
    else:
        device = "cpu"
        workers = args.workers or max(1, (os.cpu_count() or 4) - 2)
        gpu_slots = None

    print(f"[grid] {len(specs)} specs | device={device} | workers={workers} "
          f"| gpu_slots={gpu_slots}")
    if args.dry_run:
        for sp in specs[:20]:
            print("  ", sp["name"], sp["extra"])
        print(f"  ... ({len(specs)} total)")
        return

    os.makedirs(args.runs_dir, exist_ok=True)
    counter = {"done": 0, "fail": 0}
    lock = threading.Lock()

    def run(i, sp):
        out = os.path.join(args.runs_dir, sp["name"])
        env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        if gpu_slots is not None:
            env["CUDA_VISIBLE_DEVICES"] = gpu_slots[i % len(gpu_slots)]
        cmd = [sys.executable, RUN_ONE, "--system", sp["system"], "--model", sp["model"],
               "--seed", str(sp["seed"]), "--out", out, "--device", device,
               "--regime", sp["regime"], "--config", args.config] + sp["extra"]
        if args.max_steps is not None:
            cmd += ["--max-steps", str(args.max_steps)]
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        with lock:
            if r.returncode == 0:
                counter["done"] += 1
            else:
                counter["fail"] += 1
            n = counter["done"] + counter["fail"]
            tail = (r.stdout.strip().splitlines() or [""])[-1]
            if r.returncode != 0:
                tail = "FAIL: " + (r.stderr.strip().splitlines() or [""])[-1][:200]
            print(f"[{n}/{len(specs)}] {sp['name']}: {tail}", flush=True)

    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(run, i, sp) for i, sp in enumerate(specs)]
        for _ in cf.as_completed(futs):
            pass
    print(f"[grid] done={counter['done']} fail={counter['fail']}")


if __name__ == "__main__":
    main()
