"""Case-level locked-threshold alert burden, late-window rates, and consecutive-frame persistence."""
from __future__ import annotations
import math
from typing import Tuple
import numpy as np
import pandas as pd


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Two-sided 95% Wilson score confidence interval for binomial proportion k / n."""
    if n <= 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def late_window_alert_rate(
    df: pd.DataFrame,
    threshold: float,
    case_col: str = "case_id",
    time_col: str = "seconds_before_clip",
    label_col: str = "complete_cvs",
    score_col: str = "score",
    late_window_s: float = 15.0,
    strict_gt: bool = True,
) -> dict:
    """
    Denominator: cases whose sampled frames in the late window (<= late_window_s) are ALL reference-negative.
    Numerator: subset of those cases with >=1 frame exceeding `threshold` (strict > by default).
    """
    sub = df[df[time_col] <= late_window_s]
    n_neg_cases = 0
    n_alert = 0
    for _, grp in sub.groupby(case_col, sort=False):
        if int(grp[label_col].sum()) == 0:
            n_neg_cases += 1
            s = grp[score_col].to_numpy(dtype=float)
            hit = np.any(s > threshold) if strict_gt else np.any(s >= threshold)
            if hit:
                n_alert += 1
    lo, hi = wilson_ci(n_alert, n_neg_cases)
    return {
        "late_neg_cases": n_neg_cases,
        "late_alert_cases": n_alert,
        "rate": n_alert / n_neg_cases if n_neg_cases else float("nan"),
        "wilson_lo": lo,
        "wilson_hi": hi,
    }


def consecutive_persistence_alerts(
    df: pd.DataFrame,
    threshold: float,
    k_values=(1, 2, 3),
    case_col: str = "case_id",
    time_col: str = "seconds_before_clip",
    label_col: str = "complete_cvs",
    score_col: str = "score",
    strict_gt: bool = True,
) -> pd.DataFrame:
    """
    Full-window case-level consecutive-k persistence alert audit.
    Frames within each case are ordered chronologically (descending seconds_before_clip).
    An alert triggers at frame t if k consecutive sampled frames ending at t exceed `threshold`.
    """
    rows = []
    for k in k_values:
        neg_cases = 0
        neg_fp_cases = 0
        pos_cases = 0
        pos_detected = 0
        pos_premature = 0

        for _, grp in df.groupby(case_col, sort=False):
            g = grp.sort_values(time_col, ascending=False)  # chronological: 90s -> 5s
            y = g[label_col].to_numpy(dtype=int)
            s = g[score_col].to_numpy(dtype=float)
            above = (s > threshold) if strict_gt else (s >= threshold)
            # Triggered at index i if above[i-k+1 : i+1] are all True
            trig = np.zeros(len(above), dtype=bool)
            run = 0
            for i, flag in enumerate(above):
                run = run + 1 if flag else 0
                if run >= k:
                    trig[i] = True

            if y.sum() == 0:
                neg_cases += 1
                if trig.any():
                    neg_fp_cases += 1
            else:
                pos_cases += 1
                first_pos = int(np.flatnonzero(y == 1)[0])
                if np.any(trig & (y == 1)):
                    pos_detected += 1
                if np.any(trig[:first_pos]):
                    pos_premature += 1

        fpr_lo, fpr_hi = wilson_ci(neg_fp_cases, neg_cases)
        det_lo, det_hi = wilson_ci(pos_detected, pos_cases)
        pre_lo, pre_hi = wilson_ci(pos_premature, pos_cases)
        rows.append({
            "k_consecutive": k,
            "all_neg_cases": neg_cases,
            "neg_alert_cases": neg_fp_cases,
            "neg_case_fpr": neg_fp_cases / neg_cases if neg_cases else float("nan"),
            "neg_fpr_wilson_lo": fpr_lo,
            "neg_fpr_wilson_hi": fpr_hi,
            "pos_cases": pos_cases,
            "pos_detected_cases": pos_detected,
            "pos_detection_rate": pos_detected / pos_cases if pos_cases else float("nan"),
            "pos_det_wilson_lo": det_lo,
            "pos_det_wilson_hi": det_hi,
            "pos_premature_cases": pos_premature,
            "pos_premature_rate": pos_premature / pos_cases if pos_cases else float("nan"),
            "pos_pre_wilson_lo": pre_lo,
            "pos_pre_wilson_hi": pre_hi,
        })
    return pd.DataFrame(rows)
