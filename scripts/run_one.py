#!/usr/bin/env python
"""Run a single (system, model, seed) experiment and write metrics.json + rollouts.npz."""
from __future__ import annotations
import argparse
import copy
import os
import sys

import yaml

import torch as _torch
_torch.set_num_threads(1)  # one thread per process; parallelism is across processes

from radconf.train import train_one_run

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CFG = os.path.join(HERE, "..", "configs", "experiment.yaml")


def load_cfg(path):
    with open(path) as f:
        return yaml.safe_load(f)


def deep_merge(base, over):
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=DEFAULT_CFG)
    ap.add_argument("--device", default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--lambda-max", type=float, default=None)
    ap.add_argument("--noise", type=float, default=None)
    ap.add_argument("--data-frac", type=float, default=None)
    ap.add_argument("--r-far", type=float, default=None)
    ap.add_argument("--window", type=int, default=None)
    ap.add_argument("--n-train", type=int, default=None)
    ap.add_argument("--hidden", type=int, default=None)
    ap.add_argument("--teacher-mode", default=None, choices=["none", "clean", "noisy"])
    ap.add_argument("--teacher-weight", type=float, default=None)
    ap.add_argument("--teacher-noise", type=float, default=None)
    ap.add_argument("--regime", default="core")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = load_cfg(args.config)
    so = cfg.get("system_overrides", {}).get(args.system)
    if so:
        cfg = deep_merge(cfg, so)
    if args.device:
        cfg["device"] = args.device
    if args.max_steps is not None:
        cfg["train"]["max_steps"] = args.max_steps
    if args.lambda_max is not None:
        cfg["lambda_max"] = args.lambda_max
    if args.noise is not None:
        cfg["noise_sigma"] = args.noise
    if args.data_frac is not None:
        cfg["data_fraction"] = args.data_frac
    if args.r_far is not None:
        cfg["R_far_penalty"] = args.r_far
    if args.window is not None:
        cfg.setdefault("train", {})["window"] = args.window
    if args.n_train is not None:
        cfg.setdefault("data", {})["n_train"] = args.n_train
    if args.hidden is not None:
        mc = cfg.setdefault("models", {}).setdefault(args.model, {})
        mc["hidden"] = args.hidden
        mc["hidden_psi"] = args.hidden
    if args.teacher_mode is not None:
        cfg["teacher_mode"] = args.teacher_mode
    if args.teacher_weight is not None:
        cfg["teacher_weight"] = args.teacher_weight
    if args.teacher_noise is not None:
        cfg["teacher_noise"] = args.teacher_noise
    cfg["regime"] = args.regime

    mpath = os.path.join(args.out, "metrics.json")
    if os.path.exists(mpath) and not args.force:
        print(f"skip (exists): {args.out}")
        return

    rec = train_one_run(args.system, args.model, args.seed, cfg, args.out)
    mm = rec["metrics"]
    print(f"done {args.system} {args.model} seed{args.seed} "
          f"interp={mm.get('interp_nrmse'):.3g} "
          f"extrap_space={mm.get('extrap_space_nrmse'):.3g} "
          f"div_prob={mm.get('divergence_prob'):.2g} "
          f"cert_r={mm.get('certified_radius')} meas_r={mm.get('measured_radius'):.3g}")


if __name__ == "__main__":
    main()
