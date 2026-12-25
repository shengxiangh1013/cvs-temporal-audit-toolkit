"""Compute three-tier temporal audit for PercEVA-CVS (MICCAI 2026 SafeSurg Oral)
and merge with EdgeCVS-5M (DKFZ, MICCAI 2026) and SwinCVS-Frozen (UCL, IJCARS 2025).
"""
from pathlib import Path
import sys, json
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(r"D:\codex\胆道镜模型")
sys.path.insert(0, str(ROOT / "post_osf_scripts"))
from run_third_party_cvs_audit import case_bootstrap_metrics

P_LOCKED = ROOT / "final_results" / "06_predictions" / "primary_osf_locked"
ROW9B_FLOW = ROOT / "results_warning_review_v1" / "surgeon_work_20261212" / "Row9b_anchor_20261213" / "consensus_row9b_v1" / "frame_flow.csv"
PERC_DIR = ROOT / "final_submission_package_20261213" / "extensions_20261213" / "third_party_predictions" / "perceva_dl" / "outputs" / "third_party_cvs_audit" / "perceva"
AUD_DIR = ROOT / "final_submission_package_20261213" / "extensions_20261213" / "third_party_audit"


def main():
    # 1. SAGES test (300 cases, 5,400 frames) — PercEVA Stage-1 EVA-02-L (304M)
    stl = pd.read_csv(P_LOCKED / "sages_test_timeline.csv", dtype={"case_id": str})
    ps1 = pd.read_csv(PERC_DIR / "perceva_stage1_sages_test.csv")
    parts = ps1["rel_path"].str.replace("\\", "/", regex=False).str.split("/", expand=True)
    ps1["case_id"] = parts[0]
    ps1["frame_id"] = parts[1].str.extract(r"frame_(\d+)\.jpg")[0].astype(int) * 150
    s_df = stl.merge(ps1[["case_id", "frame_id", "c1_logit", "c2_logit", "c3_logit"]], on=["case_id", "frame_id"], validate="1:1")
    assert len(s_df) == 5400

    res_s1_sages = case_bootstrap_metrics(s_df, "c1_logit", "c1", "seconds_before_first_clip", interval_s=10.0)
    vote_un = case_bootstrap_metrics(s_df[s_df["c1_unanimous"] == 1], "c1_logit", "c1", "seconds_before_first_clip", interval_s=10.0)
    vote_sp = case_bootstrap_metrics(s_df[s_df["c1_unanimous"] == 0], "c1_logit", "c1", "seconds_before_first_clip", interval_s=10.0)
    print(f"[SAGES] PercEVA-Stage1 (EVA-02-L 304M): Global={res_s1_sages['global_auroc'][0]:.4f} [{res_s1_sages['global_auroc'][1]:.4f}, {res_s1_sages['global_auroc'][2]:.4f}], Same-Time={res_s1_sages['same_time_auroc'][0]:.4f} [{res_s1_sages['same_time_auroc'][1]:.4f}, {res_s1_sages['same_time_auroc'][2]:.4f}], G={res_s1_sages['gap_G'][0]:+.4f} [{res_s1_sages['gap_G'][1]:+.4f}, {res_s1_sages['gap_G'][2]:+.4f}]")
    print(f"[SAGES VOTE] PercEVA-Stage1 Same-Time: Unanimous={vote_un['same_time_auroc'][0]:.4f} vs Split={vote_sp['same_time_auroc'][0]:.4f} (Delta={vote_un['same_time_auroc'][0]-vote_sp['same_time_auroc'][0]:+.4f})")

    # 2. Endoscapes Row 9b (37 cases) — PercEVA Stage-1 (EVA-02-L) & Stage-2 (Perceiver*)
    etl = pd.read_csv(P_LOCKED / "endoscapes_test_timeline.csv", dtype={"case_id": str})
    flow = pd.read_csv(ROW9B_FLOW, dtype={"case_id": str})
    e_df = etl.merge(flow[["case_id", "frame_id", "seconds_before_first_clip", "bucket5", "status"]], on=["case_id", "frame_id"], validate="1:1")

    pe1 = pd.read_csv(PERC_DIR / "perceva_stage1_endoscapes_test_all_frames.csv", dtype={"case_id": str})
    e_df = e_df.merge(pe1[["case_id", "frame_id", "c1_logit"]].rename(columns={"c1_logit": "perc_s1_c1"}), on=["case_id", "frame_id"], validate="1:1")

    preds2 = json.loads((PERC_DIR / "stage2_endo_test_predictions.json").read_text(encoding="utf-8"))
    df2 = pd.DataFrame([{
        "case_id": str(r["video_name"]),
        "frame_id": int(r["key_frame_id"]),
        "perc_s2_c1": float(logit(np.clip(r["probs"][0], 1e-6, 1 - 1e-6))),
    } for r in preds2])
    e_df = e_df.merge(df2, on=["case_id", "frame_id"], validate="1:1")
    assert len(e_df) == 1799

    r9b_all = e_df[e_df["status"] == "eligible"].copy()
    r9b_90 = r9b_all[r9b_all["seconds_before_first_clip"] <= 90].copy()

    new_rows = [
        ("SAGES_test_90s", "PercEVA-EVA02-L (Uniandes, SafeSurg 2026)", "Third-party Stage-1 (unseen)", res_s1_sages),
    ]
    for cname, sdf in [("Endoscapes_Row9b_all_preclip", r9b_all), ("Endoscapes_Row9b_90s", r9b_90)]:
        r1 = case_bootstrap_metrics(sdf, "perc_s1_c1", "c1", "bucket5", wc_time_col="seconds_before_first_clip", interval_s=10.0)
        r2 = case_bootstrap_metrics(sdf, "perc_s2_c1", "c1", "bucket5", wc_time_col="seconds_before_first_clip", interval_s=10.0)
        new_rows.append((cname, "PercEVA-EVA02-L (Uniandes, SafeSurg 2026)", "Third-party Stage-1 (unseen)", r1))
        new_rows.append((cname, "PercEVA-Perceiver* (Uniandes, SafeSurg 2026)", "Third-party Stage-2 (ckpt mismatch*)", r2))
        print(f"[{cname}] PercEVA-Stage1: Global={r1['global_auroc'][0]:.4f}, Same-Time={r1['same_time_auroc'][0]:.4f}, G={r1['gap_G'][0]:+.4f} [{r1['gap_G'][1]:+.4f}, {r1['gap_G'][2]:+.4f}]")
        print(f"[{cname}] PercEVA-Stage2*: Global={r2['global_auroc'][0]:.4f}, Same-Time={r2['same_time_auroc'][0]:.4f}, G={r2['gap_G'][0]:+.4f} [{r2['gap_G'][1]:+.4f}, {r2['gap_G'][2]:+.4f}]")

    # Append to third_party_three_tier_audit_with_perceva.csv
    base_df = pd.read_csv(AUD_DIR / "third_party_three_tier_audit.csv")
    add = []
    for cohort, model, origin, r in new_rows:
        add.append({
            "cohort": cohort, "model": model, "origin": origin,
            "cases": r["n_cases"], "frames": r["n_frames"], "positives": r["n_pos"],
            "global_auroc": r["global_auroc"][0], "global_lo": r["global_auroc"][1], "global_hi": r["global_auroc"][2],
            "same_time_auroc": r["same_time_auroc"][0], "same_time_lo": r["same_time_auroc"][1], "same_time_hi": r["same_time_auroc"][2],
            "gap_G": r["gap_G"][0], "gap_lo": r["gap_G"][1], "gap_hi": r["gap_G"][2],
            "wc10_early_pos": r["wc10_early_pos"][0], "wc10_early_pos_lo": r["wc10_early_pos"][1], "wc10_early_pos_hi": r["wc10_early_pos"][2],
            "wc10_early_neg": r["wc10_early_neg"][0], "wc10_early_neg_lo": r["wc10_early_neg"][1], "wc10_early_neg_hi": r["wc10_early_neg"][2],
        })
    merged = pd.concat([base_df, pd.DataFrame(add)], ignore_index=True)
    merged.to_csv(AUD_DIR / "third_party_three_tier_audit_with_perceva.csv", index=False, encoding="utf-8-sig")

    # Window sensitivity for PercEVA Stage-1 on Endoscapes Row 9b
    win_base = pd.read_csv(AUD_DIR / "third_party_window_sensitivity.csv")
    win_add = []
    for W in [180, 120, 90, 60, 30]:
        sub_w = r9b_all[r9b_all["seconds_before_first_clip"] <= W].copy()
        res = case_bootstrap_metrics(sub_w, "perc_s1_c1", "c1", "bucket5", wc_time_col="seconds_before_first_clip", interval_s=10.0)
        win_add.append({
            "window_s": W, "model": "PercEVA-EVA02-L (Uniandes)",
            "cases": res["n_cases"], "frames": res["n_frames"],
            "global_auroc": res["global_auroc"][0], "global_lo": res["global_auroc"][1], "global_hi": res["global_auroc"][2],
            "same_time_auroc": res["same_time_auroc"][0], "same_time_lo": res["same_time_auroc"][1], "same_time_hi": res["same_time_auroc"][2],
            "gap_G": res["gap_G"][0], "gap_lo": res["gap_G"][1], "gap_hi": res["gap_G"][2],
        })
    pd.concat([win_base, pd.DataFrame(win_add)], ignore_index=True).to_csv(
        AUD_DIR / "third_party_window_sensitivity_with_perceva.csv", index=False, encoding="utf-8-sig"
    )
    print("Saved merged PercEVA audit tables.")


if __name__ == "__main__":
    main()
