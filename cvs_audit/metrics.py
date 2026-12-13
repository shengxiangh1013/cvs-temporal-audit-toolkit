"""Core discrimination, pair-composition decomposition, and within-case interval ranking metrics."""
from __future__ import annotations
import numpy as np
import pandas as pd


def global_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact tie-aware Mann-Whitney U AUROC (ties count as 0.5)."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=float)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    n = len(s)
    diff = np.empty(n + 1, dtype=bool)
    diff[0] = True
    diff[-1] = True
    diff[1:-1] = s_sorted[1:] != s_sorted[:-1]
    idx = np.flatnonzero(diff)
    if len(idx) == n + 1:
        sum_pos_ranks = float(np.flatnonzero(y_sorted).sum() + n1)
    else:
        starts = idx[:-1]
        ends = idx[1:]
        avg_r = 0.5 * (starts + ends - 1) + 1.0
        ranks = np.repeat(avg_r, ends - starts)
        sum_pos_ranks = float(ranks[y_sorted == 1].sum())
    return float((sum_pos_ranks - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def same_time_auroc(
    y_true: np.ndarray,
    y_score: np.ndarray,
    time_strata: np.ndarray,
) -> dict:
    """
    Exact pair-weighted Same-Time AUROC across discrete time strata (e.g., exact pre-clip
    seconds or 5-second buckets), plus equal-stratum-weighted AUROC and same-time pair fraction q.
    """
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=float)
    t = np.asarray(time_strata)

    order = np.argsort(t, kind="mergesort")
    t_sorted, y_sorted, s_sorted = t[order], y[order], s[order]
    splits = np.flatnonzero(t_sorted[1:] != t_sorted[:-1]) + 1
    starts = np.concatenate(([0], splits))
    ends = np.concatenate((splits, [len(t_sorted)]))

    num = 0.0
    den = 0.0
    eq_aucs = []
    for st, en in zip(starts, ends):
        yb = y_sorted[st:en]
        n1 = int(yb.sum())
        n0 = (en - st) - n1
        if n1 == 0 or n0 == 0:
            continue
        auc_b = global_auroc(yb, s_sorted[st:en])
        w = float(n1 * n0)
        num += w * auc_b
        den += w
        eq_aucs.append(auc_b)

    total_pairs = float(int(y.sum()) * (len(y) - int(y.sum())))
    st_auc = float(num / den) if den > 0 else float("nan")
    q_same = float(den / total_pairs) if total_pairs > 0 else 0.0
    return {
        "same_time_auroc": st_auc,
        "equal_weighted_same_time_auroc": float(np.mean(eq_aucs)) if eq_aucs else float("nan"),
        "q_same_time": q_same,
        "same_time_pairs": int(den),
        "total_pairs": int(total_pairs),
        "contributing_strata": len(eq_aucs),
    }


def decompose_global_delta(
    y_true: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    time_strata: np.ndarray,
) -> dict:
    """
    Exact additive pair-composition decomposition of Global ΔAUROC (score_a - score_b):
        ΔGlobal = q * ΔSame + (1 - q) * ΔCross
    where q is the fraction of all positive-negative frame pairs sharing the same time stratum.
    """
    g_a = global_auroc(y_true, score_a)
    g_b = global_auroc(y_true, score_b)
    st_a = same_time_auroc(y_true, score_a, time_strata)
    st_b = same_time_auroc(y_true, score_b, time_strata)

    q = st_a["q_same_time"]
    delta_global = g_a - g_b
    delta_same = st_a["same_time_auroc"] - st_b["same_time_auroc"]
    same_contrib = q * delta_same
    cross_contrib = delta_global - same_contrib
    delta_cross = cross_contrib / (1.0 - q) if q < 1.0 else float("nan")
    identity_error = abs(delta_global - (same_contrib + cross_contrib))

    return {
        "global_a": g_a,
        "global_b": g_b,
        "delta_global": delta_global,
        "same_time_a": st_a["same_time_auroc"],
        "same_time_b": st_b["same_time_auroc"],
        "delta_same_time": delta_same,
        "q_same_time": q,
        "same_time_contribution": same_contrib,
        "cross_time_contribution": cross_contrib,
        "delta_cross_time": delta_cross,
        "identity_error": identity_error,
    }


def within_case_interval_ranking(
    df: pd.DataFrame,
    case_col: str = "case_id",
    time_col: str = "seconds_before_clip",
    label_col: str = "c1",
    score_col: str = "score",
    interval_s: float = 10.0,
    tol_s: float = 1e-6,
) -> dict:
    """
    Within-case fixed-interval bidirectional ranking accuracy (equal weight per contributing case).
    Time column represents seconds BEFORE clip (larger = earlier, smaller = later).
    """
    early_pos_case_acc = []
    early_neg_case_acc = []
    n_ep_pairs = 0
    n_en_pairs = 0

    for _, grp in df.groupby(case_col, sort=False):
        t = grp[time_col].to_numpy(dtype=float)
        y = grp[label_col].to_numpy(dtype=int)
        s = grp[score_col].to_numpy(dtype=float)
        # Map exact timestamps for O(n) lookup
        ep_hits = []
        en_hits = []
        for i in range(len(t)):
            # Find j that is interval_s LATER (i.e., t[j] == t[i] - interval_s)
            matches = np.flatnonzero(np.abs((t[i] - t) - interval_s) <= tol_s)
            for j in matches:
                if y[i] == 1 and y[j] == 0:  # Early+ / Late-
                    ep_hits.append(1.0 if s[i] > s[j] else (0.5 if s[i] == s[j] else 0.0))
                elif y[i] == 0 and y[j] == 1:  # Early- / Late+
                    en_hits.append(1.0 if s[j] > s[i] else (0.5 if s[j] == s[i] else 0.0))
        if ep_hits:
            early_pos_case_acc.append(float(np.mean(ep_hits)))
            n_ep_pairs += len(ep_hits)
        if en_hits:
            early_neg_case_acc.append(float(np.mean(en_hits)))
            n_en_pairs += len(en_hits)

    return {
        "early_pos_late_neg_acc": float(np.mean(early_pos_case_acc)) if early_pos_case_acc else float("nan"),
        "early_pos_cases": len(early_pos_case_acc),
        "early_pos_pairs": n_ep_pairs,
        "early_neg_late_pos_acc": float(np.mean(early_neg_case_acc)) if early_neg_case_acc else float("nan"),
        "early_neg_cases": len(early_neg_case_acc),
        "early_neg_pairs": n_en_pairs,
    }
