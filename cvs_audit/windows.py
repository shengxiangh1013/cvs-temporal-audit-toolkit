"""Pre-clip window sensitivity analysis and Kendall's tau-b rank stability."""
from __future__ import annotations
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
from .metrics import global_auroc, same_time_auroc


def kendall_tau_b(r1, r2) -> float:
    x = np.asarray(r1, dtype=float)
    y = np.asarray(r2, dtype=float)
    n = len(x)
    c = d = tx = ty = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = np.sign(x[i] - x[j])
            dy = np.sign(y[i] - y[j])
            if dx == 0 and dy == 0:
                continue
            elif dx == 0:
                tx += 1
            elif dy == 0:
                ty += 1
            elif dx * dy > 0:
                c += 1
            else:
                d += 1
    denom = np.sqrt((c + d + tx) * (c + d + ty))
    return float((c - d) / denom) if denom > 0 else float("nan")


def pre_clip_window_sensitivity(
    df: pd.DataFrame,
    score_cols: Dict[str, str],
    windows_s: List[Optional[float]] = (None, 180.0, 120.0, 90.0, 60.0, 30.0),
    time_col: str = "seconds_before_clip",
    label_col: str = "c1",
    bucket_s: float = 5.0,
    strictly_pre_clip: bool = True,
) -> pd.DataFrame:
    """
    Evaluate Global AUROC, 5s-bucket Same-Time AUROC, G = Global - Same-Time,
    and Kendall's tau-b rank stability across pre-clip windows.
    """
    base = df[df[time_col] > 0].copy() if strictly_pre_clip else df[df[time_col] >= 0].copy()
    models = list(score_cols.keys())
    rows = []
    ref_ranks = None

    for w in windows_s:
        sub = base if w is None else base[base[time_col] <= w]
        w_label = "all_pre_clip" if w is None else f"{int(w)}s"
        y = sub[label_col].to_numpy(dtype=int)
        # Right-closed buckets (0, 5], (5, 10], ...
        buckets = np.ceil(sub[time_col].to_numpy(dtype=float) / bucket_s).astype(int)

        gl = {m: global_auroc(y, sub[score_cols[m]].to_numpy(dtype=float)) for m in models}
        ordered = sorted(models, key=lambda m: -gl[m])
        ranks = [ordered.index(m) + 1 for m in models]
        if ref_ranks is None:
            ref_ranks = ranks
        tau = kendall_tau_b(ref_ranks, ranks)

        for m in models:
            st = same_time_auroc(y, sub[score_cols[m]].to_numpy(dtype=float), buckets)
            rows.append({
                "window": w_label,
                "n_frames": len(sub),
                "n_pos": int(y.sum()),
                "model": m,
                "global_auroc": round(gl[m], 4),
                "same_time_auroc": round(st["same_time_auroc"], 4),
                "G_inflation": round(gl[m] - st["same_time_auroc"], 4),
                "rank": ordered.index(m) + 1,
                "kendall_tau_vs_ref": round(tau, 4),
            })
    return pd.DataFrame(rows)
