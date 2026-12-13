#!/usr/bin/env python3
"""
Runnable 5-second self-test on synthetic retrospective surgical audit data.
Demonstrates all modules of cvs_audit and verifies exact numerical identities.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from cvs_audit import (
    cluster_bootstrap_paired,
    consecutive_persistence_alerts,
    decompose_global_delta,
    global_auroc,
    late_window_alert_rate,
    pre_clip_window_sensitivity,
    same_time_auroc,
    within_case_interval_ranking,
)


def make_synthetic_cohort(n_cases: int = 120, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    times = np.arange(90, 0, -5, dtype=float)  # 18 fixed pre-clip points: 90s..5s
    rows = []
    for cid in range(1, n_cases + 1):
        case_quality = rng.normal(0.0, 1.0)
        for t in times:
            # Increasing prevalence closer to clip
            t_norm = (90.0 - t) / 85.0
            logit_p = -3.0 + 2.2 * t_norm + 1.1 * case_quality
            p_c1 = 1.0 / (1.0 + np.exp(-logit_p))
            c1 = int(rng.random() < p_c1)
            cvs = int(c1 == 1 and rng.random() < (0.15 + 0.35 * t_norm))

            # Time-only score depends ONLY on t
            s_time = 1.0 / (1.0 + np.exp(-(-2.2 + 2.0 * t_norm)))
            # Visual model captures true anatomical signal + mild noise
            s_vis = 1.0 / (1.0 + np.exp(-(logit_p + rng.normal(0.0, 0.9))))
            # Image+Time fusion
            s_fuse = 0.75 * s_vis + 0.25 * s_time
            # Weaker model
            s_weak = 1.0 / (1.0 + np.exp(-(0.5 * logit_p + rng.normal(0.0, 1.4))))
            rows.append({
                "case_id": f"SYN_{cid:03d}",
                "seconds_before_clip": t,
                "c1": c1,
                "complete_cvs": cvs,
                "score_time_only": s_time,
                "score_visual": s_vis,
                "score_fusion": s_fuse,
                "score_weak": s_weak,
            })
    return pd.DataFrame(rows)


def main():
    df = make_synthetic_cohort(n_cases=120, seed=42)
    print(f"Synthetic cohort: {df['case_id'].nunique()} cases, {len(df)} frames, "
          f"C1+ = {df['c1'].sum()}, Complete CVS+ = {df['complete_cvs'].sum()}\n")

    # 1. Exact pair-composition decomposition (Image+Time vs Time-only)
    dec = decompose_global_delta(
        df["c1"].to_numpy(),
        df["score_fusion"].to_numpy(),
        df["score_time_only"].to_numpy(),
        df["seconds_before_clip"].to_numpy(),
    )
    assert dec["identity_error"] < 1e-12, f"Identity error too large: {dec['identity_error']}"
    assert abs(dec["same_time_b"] - 0.5) < 1e-12, "Time-only Same-Time AUROC must equal 0.5000"
    print("=== 1. H1-Style Exact Decomposition (Fusion vs Time-Only) ===")
    print(f"  Global ΔAUROC = {dec['delta_global']:+.4f} "
          f"(Same-time contrib = {dec['same_time_contribution']:+.4f}, "
          f"Cross-time contrib = {dec['cross_time_contribution']:+.4f}, "
          f"q = {100*dec['q_same_time']:.2f}%, err = {dec['identity_error']:.2e})")

    # 2. Whole-case cluster bootstrap (fast B=200 for demo)
    def eval_fn(sub: pd.DataFrame):
        g_v = global_auroc(sub["c1"], sub["score_visual"])
        st_v = same_time_auroc(sub["c1"], sub["score_visual"], sub["seconds_before_clip"])["same_time_auroc"]
        g_t = global_auroc(sub["c1"], sub["score_time_only"])
        g_f = global_auroc(sub["c1"], sub["score_fusion"])
        return {"visual_global": g_v, "visual_same_time": st_v, "G_inflation": g_v - st_v, "H1_delta": g_f - g_t}

    boot = cluster_bootstrap_paired(df, eval_fn, n_boot=200, seed=20261205)
    print("\n=== 2. Case-Level Cluster Bootstrap (B=200 Demo) ===")
    for k, v in boot.items():
        print(f"  {k:18s}: {v['point']:.4f} [{v['ci_lo']:.4f}, {v['ci_hi']:.4f}]")

    # 3. Within-case 10s bidirectional ranking
    w10 = within_case_interval_ranking(df, score_col="score_visual", interval_s=10.0)
    print("\n=== 3. Within-Case 10s Bidirectional Ranking ===")
    print(f"  Early+/Late-: {w10['early_pos_late_neg_acc']:.4f} ({w10['early_pos_pairs']} pairs / {w10['early_pos_cases']} cases)")
    print(f"  Early-/Late+: {w10['early_neg_late_pos_acc']:.4f} ({w10['early_neg_pairs']} pairs / {w10['early_neg_cases']} cases)")

    # 4. Pre-clip window sensitivity
    ws = pre_clip_window_sensitivity(
        df,
        score_cols={"Visual": "score_visual", "Weak": "score_weak"},
        windows_s=[None, 60.0, 30.0],
    )
    print("\n=== 4. Pre-Clip Window Sensitivity ===")
    print(ws.to_string(index=False))

    # 5. Case-level alert & consecutive persistence audit
    thr = float(np.quantile(df.loc[df["complete_cvs"] == 0, "score_visual"], 0.90))
    late = late_window_alert_rate(df, threshold=thr, score_col="score_visual", late_window_s=15.0)
    pers = consecutive_persistence_alerts(df, threshold=thr, k_values=(1, 2, 3), score_col="score_visual")
    print(f"\n=== 5. Case-Level Alerts (demo threshold={thr:.3f}) ===")
    print(f"  Late-15s alert among late-negative cases: {late['late_alert_cases']}/{late['late_neg_cases']} "
          f"({100*late['rate']:.1f}%, Wilson [{100*late['wilson_lo']:.1f}%, {100*late['wilson_hi']:.1f}%])")
    print(pers[["k_consecutive", "neg_alert_cases", "all_neg_cases", "neg_case_fpr", "pos_detected_cases", "pos_cases", "pos_detection_rate"]].to_string(index=False))
    print("\nALL SELF-CHECKS PASSED!")


if __name__ == "__main__":
    main()
