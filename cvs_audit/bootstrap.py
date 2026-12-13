"""Case-level cluster bootstrap with shared resamples for paired comparisons."""
from __future__ import annotations
from typing import Callable, Dict
import numpy as np
import pandas as pd


def cluster_bootstrap_paired(
    df: pd.DataFrame,
    metric_fn: Callable[[pd.DataFrame], Dict[str, float]],
    case_col: str = "case_id",
    n_boot: int = 2000,
    seed: int = 20261205,
) -> Dict[str, Dict[str, float]]:
    """
    Perform whole-case cluster bootstrap with replacement.
    `metric_fn(df_sub)` returns a dict of scalar metric names -> values.
    All metrics in each replicate share the exact same sampled cases.
    """
    point = metric_fn(df)
    rng = np.random.default_rng(seed)
    case_ids = sorted(df[case_col].unique().tolist())
    n_cases = len(case_ids)
    groups = [df.index[df[case_col] == cid].to_numpy() for cid in case_ids]

    keys = list(point.keys())
    draws = {k: np.full(n_boot, np.nan, dtype=float) for k in keys}

    for b in range(n_boot):
        picked = rng.integers(0, n_cases, size=n_cases)
        idx = np.concatenate([groups[i] for i in picked])
        res = metric_fn(df.loc[idx])
        for k in keys:
            draws[k][b] = res.get(k, np.nan)

    out = {}
    for k in keys:
        valid = draws[k][~np.isnan(draws[k])]
        out[k] = {
            "point": float(point[k]),
            "ci_lo": float(np.percentile(valid, 2.5)) if len(valid) else float("nan"),
            "ci_hi": float(np.percentile(valid, 97.5)) if len(valid) else float("nan"),
            "valid_replicates": int(len(valid)),
        }
    return out
