"""Collect per-run metrics.json files into a tidy DataFrame and summary tables."""
from __future__ import annotations
import glob
import os

import numpy as np
import pandas as pd

from .utils import load_json


def load_runs(runs_dir: str) -> pd.DataFrame:
    rows = []
    for d in sorted(glob.glob(os.path.join(runs_dir, "*"))):
        mp = os.path.join(d, "metrics.json")
        if not os.path.exists(mp):
            continue
        rec = load_json(mp)
        row = {
            "system": rec.get("system"),
            "model": rec.get("model"),
            "seed": rec.get("seed"),
            "regime": rec.get("regime", "core"),
            "run_dir": d,
        }
        for k, v in rec.get("metrics", {}).items():
            if isinstance(v, bool) or isinstance(v, (int, float)) or v is None:
                row[k] = v
        for k, v in rec.get("config", {}).items():
            row[f"cfg_{k}"] = v
        rows.append(row)
    return pd.DataFrame(rows)


def mean_ci(series: pd.Series, ci: float = 0.95):
    s = series.replace([np.inf, -np.inf], np.nan).dropna()
    if len(s) == 0:
        return np.nan, np.nan
    m = float(s.mean())
    if len(s) < 2:
        return m, 0.0
    sd = float(s.std(ddof=1))
    half = 1.96 * sd / np.sqrt(len(s))
    return m, half


def summarize(df: pd.DataFrame, metric: str, by=("system", "model"), regime="core") -> pd.DataFrame:
    sub = df[df["regime"] == regime] if "regime" in df else df
    out = []
    for keys, g in sub.groupby(list(by)):
        m, half = mean_ci(g[metric]) if metric in g else (np.nan, np.nan)
        rec = dict(zip(by, keys if isinstance(keys, tuple) else (keys,)))
        rec[f"{metric}_mean"] = m
        rec[f"{metric}_ci"] = half
        rec["n"] = len(g)
        out.append(rec)
    return pd.DataFrame(out)


def pivot_mean(df: pd.DataFrame, metric: str, regime="core") -> pd.DataFrame:
    s = summarize(df, metric, by=("system", "model"), regime=regime)
    if s.empty:
        return pd.DataFrame()
    return s.pivot(index="system", columns="model", values=f"{metric}_mean")
