"""Local CPU Third-Party Temporal Audit for EdgeCVS-5M (DKFZ, MICCAI 2026) and
SwinCVS (UCL, IJCARS 2025) against our locked three-tier temporal framework.

Read-only on all frozen OSF assets. Uses the exact public `cvs_temporal_audit_toolkit`
metrics and B=2000 case-level bootstrap (seed=20261205).
"""
from pathlib import Path
import sys, json, hashlib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(r"D:\codex\胆道镜模型")
sys.path.insert(0, str(ROOT / "cvs_temporal_audit_toolkit"))
sys.path.insert(0, str(ROOT / "closeout_20261213"))

from cvs_audit.metrics import global_auroc, same_time_auroc, within_case_interval_ranking

PRED_DIR = ROOT / "final_submission_package_20261213" / "extensions_20261213" / "third_party_predictions"
OUT_DIR = ROOT / "final_submission_package_20261213" / "extensions_20261213" / "third_party_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)

P_LOCKED = ROOT / "final_results" / "06_predictions" / "primary_osf_locked"
ROW9B_FLOW = ROOT / "results_warning_review_v1" / "surgeon_work_20261212" / "Row9b_anchor_20261213" / "consensus_row9b_v1" / "frame_flow.csv"

B = 2000
SEED = 20261205


def case_bootstrap_metrics(df, score_col, label_col, time_col, case_col="case_id", wc_time_col=None, interval_s=10.0):
    """Exact case-level bootstrap (B=2000, seed=20261205) for Global, Same-Time, G,
    and Within-Case 10s directional pair accuracies (equal weight per contributing case)."""
    if wc_time_col is None:
        wc_time_col = time_col
    cases = sorted(df[case_col].unique())
    case_groups = {c: df[df[case_col] == c] for c in cases}

    y_all = df[label_col].to_numpy(dtype=int)
    s_all = df[score_col].to_numpy(dtype=float)
    t_all = df[time_col].to_numpy()
    g_pt = global_auroc(y_all, s_all)
    st_pt = same_time_auroc(y_all, s_all, t_all)["same_time_auroc"] if isinstance(same_time_auroc(y_all, s_all, t_all), dict) else same_time_auroc(y_all, s_all, t_all)
    gap_pt = g_pt - st_pt if np.isfinite(g_pt) and np.isfinite(st_pt) else np.nan
    wc_pt = within_case_interval_ranking(df, case_col=case_col, time_col=wc_time_col, label_col=label_col, score_col=score_col, interval_s=interval_s)
    pt = (g_pt, st_pt, gap_pt, wc_pt["early_pos_late_neg_acc"], wc_pt["early_neg_late_pos_acc"])

    rng = np.random.default_rng(SEED)
    n_c = len(cases)
    idx_draws = rng.integers(0, n_c, size=(B, n_c))

    c_y = [case_groups[c][label_col].to_numpy(dtype=int) for c in cases]
    c_s = [case_groups[c][score_col].to_numpy(dtype=float) for c in cases]
    c_t = [case_groups[c][time_col].to_numpy() for c in cases]

    # Per-case equal-weight within-case accuracy
    c_wc_ep = np.zeros((n_c, 2))  # (case_acc, has_ep)
    c_wc_en = np.zeros((n_c, 2))  # (case_acc, has_en)
    for i, c in enumerate(cases):
        wc_i = within_case_interval_ranking(case_groups[c], case_col=case_col, time_col=wc_time_col, label_col=label_col, score_col=score_col, interval_s=interval_s)
        if wc_i["early_pos_cases"] > 0:
            c_wc_ep[i] = [wc_i["early_pos_late_neg_acc"], 1.0]
        if wc_i["early_neg_cases"] > 0:
            c_wc_en[i] = [wc_i["early_neg_late_pos_acc"], 1.0]

    # Fast rank-based weighted AUROC for Global & Same-Time
    all_y = np.concatenate(c_y)
    all_s = np.concatenate(c_s)
    all_t = np.concatenate(c_t)
    all_cid = np.concatenate([np.full(len(c_y[i]), i, dtype=int) for i in range(n_c)])

    w_mat = np.zeros((B, n_c), dtype=float)
    for b in range(B):
        w_mat[b] = np.bincount(idx_draws[b], minlength=n_c)

    def fast_weighted_auc(y, s, cid, W):
        order = np.argsort(s, kind="mergesort")
        s_ord = s[order]
        y_ord = y[order]
        c_ord = cid[order]
        starts = np.r_[0, np.flatnonzero(np.diff(s_ord)) + 1]
        pw = W[:, c_ord]
        pos = np.add.reduceat(pw * y_ord, starts, axis=1)
        neg = np.add.reduceat(pw * (1 - y_ord), starts, axis=1)
        num = (pos * (np.cumsum(neg, axis=1) - 0.5 * neg)).sum(axis=1)
        den = pos.sum(axis=1) * neg.sum(axis=1)
        return np.divide(num, den, out=np.full(len(W), np.nan), where=den > 0)

    g_draws = fast_weighted_auc(all_y, all_s, all_cid, w_mat)

    # Exact pair-weighted Same-Time AUROC across bootstrap draws
    st_num = np.zeros(B, dtype=float)
    st_den = np.zeros(B, dtype=float)
    for tv in np.unique(all_t):
        mask = all_t == tv
        yt, st_s, ct = all_y[mask], all_s[mask], all_cid[mask]
        if yt.sum() == 0 or (1 - yt).sum() == 0:
            continue
        order = np.argsort(st_s, kind="mergesort")
        s_ord, y_ord, c_ord = st_s[order], yt[order], ct[order]
        starts = np.r_[0, np.flatnonzero(np.diff(s_ord)) + 1]
        pw = w_mat[:, c_ord]
        pos = np.add.reduceat(pw * y_ord, starts, axis=1)
        neg = np.add.reduceat(pw * (1 - y_ord), starts, axis=1)
        st_num += (pos * (np.cumsum(neg, axis=1) - 0.5 * neg)).sum(axis=1)
        st_den += pos.sum(axis=1) * neg.sum(axis=1)
    st_draws = np.divide(st_num, st_den, out=np.full(B, np.nan), where=st_den > 0)
    gap_draws = g_draws - st_draws

    ep_num = w_mat @ c_wc_ep[:, 0]
    ep_den = w_mat @ c_wc_ep[:, 1]
    ep_draws = np.divide(ep_num, ep_den, out=np.full(B, np.nan), where=ep_den > 0)

    en_num = w_mat @ c_wc_en[:, 0]
    en_den = w_mat @ c_wc_en[:, 1]
    en_draws = np.divide(en_num, en_den, out=np.full(B, np.nan), where=en_den > 0)

    def summarize(point, draws):
        v = draws[np.isfinite(draws)]
        lo, hi = np.percentile(v, [2.5, 97.5]) if len(v) else (np.nan, np.nan)
        return float(point), float(lo), float(hi)

    return {
        "global_auroc": summarize(pt[0], g_draws),
        "same_time_auroc": summarize(pt[1], st_draws),
        "gap_G": summarize(pt[2], gap_draws),
        "wc10_early_pos": summarize(pt[3], ep_draws),
        "wc10_early_neg": summarize(pt[4], en_draws),
        "n_cases": n_c,
        "n_frames": len(df),
        "n_pos": int(all_y.sum()),
    }


def main():
    # =========================================================================
    # 1. SAGES OFFICIAL TEST (300 cases, 5,400 frames) — EdgeCVS-5M (Unseen!)
    # =========================================================================
    sages_tl = pd.read_csv(P_LOCKED / "sages_test_timeline.csv", dtype={"case_id": str})
    ec_sages = pd.read_csv(PRED_DIR / "edgecvs5m_sages_test.csv")
    # Parse rel_path: <uuid>/frame_0000.jpg -> case_id, frame_id = idx * 150
    parts = ec_sages["rel_path"].str.replace("\\", "/", regex=False).str.split("/", expand=True)
    ec_sages["case_id"] = parts[0]
    ec_sages["frame_id"] = parts[1].str.extract(r"frame_(\d+)\.jpg")[0].astype(int) * 150
    sages_df = sages_tl.merge(
        ec_sages[["case_id", "frame_id", "c1_logit", "c2_logit", "c3_logit", "c1_prob", "c2_prob", "c3_prob"]],
        on=["case_id", "frame_id"],
        how="inner",
        validate="one_to_one",
    )
    assert len(sages_df) == 5400, f"Expected 5400 SAGES rows, got {len(sages_df)}"

    # Official sanity check: SAGES-CVS 2024 mAP (mean AP of C1, C2, C3; paper reports 66.4)
    ap_c1 = average_precision_score(sages_df["c1"], sages_df["c1_prob"])
    ap_c2 = average_precision_score(sages_df["c2"], sages_df["c2_prob"])
    ap_c3 = average_precision_score(sages_df["c3"], sages_df["c3_prob"])
    sages_map = float(np.mean([ap_c1, ap_c2, ap_c3]))
    # Also check majority-vote vs mean-rater (in case SAGES official mAP uses majority vote)
    print(f"[SANITY CHECK] EdgeCVS-5M SAGES-CVS 2024 Test mAP = {sages_map*100:.2f}% (C1={ap_c1*100:.2f}%, C2={ap_c2*100:.2f}%, C3={ap_c3*100:.2f}%)")
    print(f"               AUROCs: C1={roc_auc_score(sages_df['c1'], sages_df['c1_logit']):.4f}, C2={roc_auc_score(sages_df['c2'], sages_df['c2_logit']):.4f}, C3={roc_auc_score(sages_df['c3'], sages_df['c3_logit']):.4f}")

    # Load our 3 primary models on SAGES for direct side-by-side comparison
    for m in ["EndoViT_Standard", "ConvNeXt_Base", "DINOv2_Large"]:
        mp = pd.read_csv(P_LOCKED / f"sages_test_{m}_logits.csv", dtype={"case_id": str})
        sages_df = sages_df.merge(
            mp[["case_id", "frame_id", "c1_logit"]].rename(columns={"c1_logit": f"{m}_c1"}),
            on=["case_id", "frame_id"],
            validate="one_to_one",
        )

    rows = []
    for label, col, origin in [
        ("EdgeCVS-5M (DKFZ, MICCAI 2026)", "c1_logit", "Third-party (unseen)"),
        ("EndoViT-Standard (512)", "EndoViT_Standard_c1", "Internal primary"),
        ("ConvNeXt-Base (384)", "ConvNeXt_Base_c1", "Internal primary"),
        ("DINOv2-Large (336)", "DINOv2_Large_c1", "Internal primary"),
    ]:
        res = case_bootstrap_metrics(sages_df, col, "c1", "seconds_before_first_clip", interval_s=10.0)
        rows.append({"cohort": "SAGES_test_90s", "model": label, "origin": origin, **res})

    # Vote stratification on SAGES for EdgeCVS-5M!
    sages_un = sages_df[sages_df["c1_unanimous"] == 1]
    sages_sp = sages_df[sages_df["c1_unanimous"] == 0]
    vote_un = case_bootstrap_metrics(sages_un, "c1_logit", "c1", "seconds_before_first_clip", interval_s=10.0)
    vote_sp = case_bootstrap_metrics(sages_sp, "c1_logit", "c1", "seconds_before_first_clip", interval_s=10.0)
    print(f"[VOTE STRAT] EdgeCVS-5M Same-Time C1 AUROC: Unanimous={vote_un['same_time_auroc'][0]:.4f} [{vote_un['same_time_auroc'][1]:.4f}, {vote_un['same_time_auroc'][2]:.4f}] vs Split={vote_sp['same_time_auroc'][0]:.4f} [{vote_sp['same_time_auroc'][1]:.4f}, {vote_sp['same_time_auroc'][2]:.4f}] (Delta={vote_un['same_time_auroc'][0]-vote_sp['same_time_auroc'][0]:+.4f})")

    # =========================================================================
    # 2. ENDOSCAPES2023 TEST (Row 9a 40 cases & Row 9b 37 adjudicated pre-clip)
    # =========================================================================
    endo_tl = pd.read_csv(P_LOCKED / "endoscapes_test_timeline.csv", dtype={"case_id": str})
    flow = pd.read_csv(ROW9B_FLOW, dtype={"case_id": str})
    endo_df = endo_tl.merge(
        flow[["case_id", "frame_id", "seconds_before_first_clip", "bucket5", "status"]],
        on=["case_id", "frame_id"],
        validate="one_to_one",
    )

    # Merge SwinCVS (strictly unseen on Endoscapes test!)
    swin = pd.read_csv(PRED_DIR / "swincvs_frozen_endp_endoscapes_test.csv", dtype={"case_id": str})
    endo_df = endo_df.merge(
        swin[["case_id", "frame_id", "c1_logit", "c2_logit", "c3_logit", "c1_prob", "c2_prob", "c3_prob"]].rename(
            columns={c: f"swin_{c}" for c in ["c1_logit", "c2_logit", "c3_logit", "c1_prob", "c2_prob", "c3_prob"]}
        ),
        on=["case_id", "frame_id"],
        validate="one_to_one",
    )

    # Merge EdgeCVS-5M on Endoscapes test
    ec_endo = pd.read_csv(PRED_DIR / "edgecvs5m_endoscapes_test.csv")
    eparts = ec_endo["rel_path"].str.replace(".jpg", "", regex=False).str.split("_", expand=True)
    ec_endo["case_id"] = eparts[0]
    ec_endo["frame_id"] = eparts[1].astype(int)
    endo_df = endo_df.merge(
        ec_endo[["case_id", "frame_id", "c1_logit", "c2_logit", "c3_logit", "c1_prob", "c2_prob", "c3_prob"]].rename(
            columns={c: f"ec_{c}" for c in ["c1_logit", "c2_logit", "c3_logit", "c1_prob", "c2_prob", "c3_prob"]}
        ),
        on=["case_id", "frame_id"],
        validate="one_to_one",
    )
    assert len(endo_df) == 1799

    # Sanity check SwinCVS official Endoscapes test mAP
    swin_ap1 = average_precision_score(endo_df["c1"], endo_df["swin_c1_prob"])
    swin_ap2 = average_precision_score(endo_df["c2"], endo_df["swin_c2_prob"])
    swin_ap3 = average_precision_score(endo_df["c3"], endo_df["swin_c3_prob"])
    print(f"[SANITY CHECK] SwinCVS (Frozen ENDP) Endoscapes2023 Test mAP = {np.mean([swin_ap1, swin_ap2, swin_ap3])*100:.2f}% (C1={swin_ap1*100:.2f}%, C2={swin_ap2*100:.2f}%, C3={swin_ap3*100:.2f}%)")
    ec_e_ap1 = average_precision_score(endo_df["c1"], endo_df["ec_c1_prob"])
    ec_e_ap2 = average_precision_score(endo_df["c2"], endo_df["ec_c2_prob"])
    ec_e_ap3 = average_precision_score(endo_df["c3"], endo_df["ec_c3_prob"])
    print(f"[SANITY CHECK] EdgeCVS-5M Endoscapes2023 Test mAP = {np.mean([ec_e_ap1, ec_e_ap2, ec_e_ap3])*100:.2f}% (C1={ec_e_ap1*100:.2f}%, C2={ec_e_ap2*100:.2f}%, C3={ec_e_ap3*100:.2f}%)")

    # Merge our 3 primary models on Endoscapes
    for m in ["EndoViT_Standard", "ConvNeXt_Base", "DINOv2_Large"]:
        mp = pd.read_csv(P_LOCKED / f"endoscapes_test_{m}_logits.csv", dtype={"case_id": str})
        endo_df = endo_df.merge(
            mp[["case_id", "frame_id", "c1_logit"]].rename(columns={"c1_logit": f"{m}_c1"}),
            on=["case_id", "frame_id"],
            validate="one_to_one",
        )

    # Row 9b strictly pre-clip eligible (37 cases, 1,690 frames) and 90s window (595 frames)
    r9b_all = endo_df[endo_df["status"] == "eligible"].copy()
    assert len(r9b_all) == 1690 and r9b_all["case_id"].nunique() == 37
    r9b_90 = r9b_all[r9b_all["seconds_before_first_clip"] <= 90].copy()
    assert len(r9b_90) == 595

    for cohort_name, sub_df, tcol in [
        ("Endoscapes_Row9b_all_preclip", r9b_all, "bucket5"),
        ("Endoscapes_Row9b_90s", r9b_90, "bucket5"),
    ]:
        for label, col, origin in [
            ("SwinCVS-Frozen (UCL, IJCARS 2025)", "swin_c1_logit", "Third-party temporal (unseen)"),
            ("EdgeCVS-5M (DKFZ, MICCAI 2026)", "ec_c1_logit", "Third-party single-frame*"),
            ("EndoViT-Standard (512)", "EndoViT_Standard_c1", "Internal primary"),
            ("ConvNeXt-Base (384)", "ConvNeXt_Base_c1", "Internal primary"),
            ("DINOv2-Large (336)", "DINOv2_Large_c1", "Internal primary"),
        ]:
            # For within-case 10s on Endoscapes, use actual seconds_before_first_clip for delta_t=10
            # Wait: let's match our canonical Row 9b bucket5 for Same-Time AUROC!
            # Compute Same-Time on bucket5 (5-second bins) and within-case 10s on seconds_before_first_clip
            res = case_bootstrap_metrics(sub_df, col, "c1", tcol, wc_time_col="seconds_before_first_clip", interval_s=10.0)
            rows.append({"cohort": cohort_name, "model": label, "origin": origin, **res})

    # Window sensitivity on Row 9b for SwinCVS & EdgeCVS-5M (180s, 120s, 90s, 60s, 30s)
    win_rows = []
    for W in [180, 120, 90, 60, 30]:
        sub_w = r9b_all[r9b_all["seconds_before_first_clip"] <= W].copy()
        for label, col in [
            ("SwinCVS-Frozen (UCL)", "swin_c1_logit"),
            ("EdgeCVS-5M (DKFZ)", "ec_c1_logit"),
            ("DINOv2-Large (336)", "DINOv2_Large_c1"),
            ("ConvNeXt-Base (384)", "ConvNeXt_Base_c1"),
            ("EndoViT-Standard (512)", "EndoViT_Standard_c1"),
        ]:
            res = case_bootstrap_metrics(sub_w, col, "c1", "bucket5", wc_time_col="seconds_before_first_clip", interval_s=10.0)
            win_rows.append({
                "window_s": W, "model": label,
                "cases": res["n_cases"], "frames": res["n_frames"],
                "global_auroc": res["global_auroc"][0],
                "global_lo": res["global_auroc"][1], "global_hi": res["global_auroc"][2],
                "same_time_auroc": res["same_time_auroc"][0],
                "same_time_lo": res["same_time_auroc"][1], "same_time_hi": res["same_time_auroc"][2],
                "gap_G": res["gap_G"][0], "gap_lo": res["gap_G"][1], "gap_hi": res["gap_G"][2],
            })

    # Flatten main table
    flat = []
    for r in rows:
        flat.append({
            "cohort": r["cohort"], "model": r["model"], "origin": r["origin"],
            "cases": r["n_cases"], "frames": r["n_frames"], "positives": r["n_pos"],
            "global_auroc": r["global_auroc"][0], "global_lo": r["global_auroc"][1], "global_hi": r["global_auroc"][2],
            "same_time_auroc": r["same_time_auroc"][0], "same_time_lo": r["same_time_auroc"][1], "same_time_hi": r["same_time_auroc"][2],
            "gap_G": r["gap_G"][0], "gap_lo": r["gap_G"][1], "gap_hi": r["gap_G"][2],
            "wc10_early_pos": r["wc10_early_pos"][0], "wc10_early_pos_lo": r["wc10_early_pos"][1], "wc10_early_pos_hi": r["wc10_early_pos"][2],
            "wc10_early_neg": r["wc10_early_neg"][0], "wc10_early_neg_lo": r["wc10_early_neg"][1], "wc10_early_neg_hi": r["wc10_early_neg"][2],
        })
    df_main = pd.DataFrame(flat)
    df_win = pd.DataFrame(win_rows)
    df_main.to_csv(OUT_DIR / "third_party_three_tier_audit.csv", index=False, encoding="utf-8-sig")
    df_win.to_csv(OUT_DIR / "third_party_window_sensitivity.csv", index=False, encoding="utf-8-sig")

    summary = {
        "edgecvs5m_sages_test_mAP": {"mAP": sages_map, "C1": ap_c1, "C2": ap_c2, "C3": ap_c3},
        "edgecvs5m_sages_vote_strat": {
            "unanimous_same_time": vote_un["same_time_auroc"],
            "split_same_time": vote_sp["same_time_auroc"],
            "delta_point": vote_un["same_time_auroc"][0] - vote_sp["same_time_auroc"][0],
        },
        "swincvs_endoscapes_test_mAP": {"mAP": float(np.mean([swin_ap1, swin_ap2, swin_ap3])), "C1": swin_ap1, "C2": swin_ap2, "C3": swin_ap3},
        "edgecvs5m_endoscapes_test_mAP": {"mAP": float(np.mean([ec_e_ap1, ec_e_ap2, ec_e_ap3])), "C1": ec_e_ap1, "C2": ec_e_ap2, "C3": ec_e_ap3},
    }
    (OUT_DIR / "third_party_audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== MAIN THREE-TIER AUDIT ===")
    cols_show = ["cohort", "model", "global_auroc", "same_time_auroc", "gap_G", "gap_lo", "gap_hi"]
    print(df_main[cols_show].round(4).to_string(index=False))
    print("\n=== ENDOSCAPES ROW 9B WINDOW SENSITIVITY ===")
    print(df_win[["window_s", "model", "global_auroc", "same_time_auroc", "gap_G"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
