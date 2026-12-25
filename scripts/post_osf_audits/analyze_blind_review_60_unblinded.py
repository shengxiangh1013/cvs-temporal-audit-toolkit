#!/usr/bin/env python3
"""
Unblinded Failure Attribution & Inter-Rater Agreement Analysis (60 Extreme Error Frames)
Read-only on all locked CSVs and blind_review_key_DO_NOT_OPEN_BEFORE_GRADING.csv.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(r"d:\codex\胆道镜模型")
CAND_DIR = ROOT / "cvs_reader" / "candidate_60_v11"
KEY_PATH = ROOT / "results_gpt_addons" / "blind_review_60_frames" / "blind_review_key_DO_NOT_OPEN_BEFORE_GRADING.csv"
OUT_DIR = ROOT / "results_gpt_addons" / "blind_review_60_unblinded"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CAT_LABELS = {
    0: "Unattributed (early/fat/blur/clear)",
    1: "Adhesion/Fibrosis",
    2: "Blood/Exudate/Smoke",
    3: "Instrument Occlusion",
    4: "Anatomic Variant/Viewpoint",
    5: "Ambiguous Boundary",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cohen_kappa(y1, y2):
    y1 = np.asarray(y1)
    y2 = np.asarray(y2)
    cats = sorted(set(y1.tolist()) | set(y2.tolist()))
    po = float(np.mean(y1 == y2))
    pe = float(sum(np.mean(y1 == k) * np.mean(y2 == k) for k in cats))
    k = (po - pe) / (1.0 - pe) if pe < 1.0 else 1.0
    return po, k


def fleiss_kappa(ratings_list):
    # ratings_list: list of 1D arrays of length N (M raters)
    arr = np.vstack([np.asarray(r) for r in ratings_list]).T  # (N, M)
    N, M = arr.shape
    cats = sorted(set(arr.flatten().tolist()))
    counts = np.zeros((N, len(cats)), dtype=float)
    for j, c in enumerate(cats):
        counts[:, j] = np.sum(arr == c, axis=1)
    p_j = np.sum(counts, axis=0) / (N * M)
    P_i = (np.sum(counts ** 2, axis=1) - M) / (M * (M - 1))
    P_bar = float(np.mean(P_i))
    P_e = float(np.sum(p_j ** 2))
    k = (P_bar - P_e) / (1.0 - P_e) if P_e < 1.0 else 1.0
    return P_bar, k


def load_reader(path: Path, tag: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    out = pd.DataFrame({
        "blind_id": df["blind_id"],
        f"c1_{tag}": df["c1_visible_0_or_1"].astype(int),
        f"conf_{tag}": df["c1_confidence_1_to_5"].astype(int),
        f"c2_{tag}": df["c2"].astype(int),
        f"c3_{tag}": df["c3"].astype(int),
        f"full_{tag}": df["full_cvs"].astype(int),
        f"cat_{tag}": df["failure_category_1_to_5"].fillna(0).astype(int),
        f"notes_{tag}": df["notes"].fillna(""),
    })
    return out


def main():
    key = pd.read_csv(KEY_PATH)
    # Deduplicated 3 distinct locked raters:
    # C = Junior Surgeon (independent blind)
    # E = Senior Surgeon (AI-assisted review / adjudication)
    # D = Multimodal LLM Carbon (independent blind; identical to A)
    p_c = CAND_DIR / "locked_C.csv"
    p_e = CAND_DIR / "locked_E.csv"
    p_d = CAND_DIR / "locked_D.csv"
    p_a = CAND_DIR / "locked_A.csv"

    df_c = load_reader(p_c, "C")
    df_e = load_reader(p_e, "E")
    df_d = load_reader(p_d, "LLM")

    merged = key.merge(df_c, on="blind_id").merge(df_e, on="blind_id").merge(df_d, on="blind_id")
    merged.to_csv(OUT_DIR / "unblinded_60_frames_merged.csv", index=False, encoding="utf-8-sig")

    # 1. Inter-rater agreement table
    agree_rows = []
    for field, label in [
        ("c1", "C1 (Two Structures)"),
        ("c2", "C2 (Triangle Cleared)"),
        ("c3", "C3 (Cystic Plate)"),
        ("full", "Complete CVS"),
        ("cat", "Difficulty Category (0-5)"),
    ]:
        pbar, fk = fleiss_kappa([merged[f"{field}_C"], merged[f"{field}_E"], merged[f"{field}_LLM"]])
        po_ce, k_ce = cohen_kappa(merged[f"{field}_C"], merged[f"{field}_E"])
        po_cl, k_cl = cohen_kappa(merged[f"{field}_C"], merged[f"{field}_LLM"])
        po_el, k_el = cohen_kappa(merged[f"{field}_E"], merged[f"{field}_LLM"])
        agree_rows.append({
            "criterion": label,
            "fleiss_3way_Pbar": round(pbar, 4),
            "fleiss_3way_kappa": round(fk, 4),
            "C_vs_E_agree": round(po_ce, 4),
            "C_vs_E_kappa": round(k_ce, 4),
            "C_vs_LLM_agree": round(po_cl, 4),
            "C_vs_LLM_kappa": round(k_cl, 4),
            "E_vs_LLM_agree": round(po_el, 4),
            "E_vs_LLM_kappa": round(k_el, 4),
        })
    agree_df = pd.DataFrame(agree_rows)
    agree_df.to_csv(OUT_DIR / "table_inter_rater_agreement.csv", index=False, encoding="utf-8-sig")

    # 2. Agreement with Official Dataset Ground Truth (c1_gt) overall & by cohort / error_type
    gt_rows = []
    for scope_name, sub in [
        ("All_60", merged),
        ("SAGES_test_30", merged[merged["cohort"] == "SAGES_test"]),
        ("Endoscapes_test_30", merged[merged["cohort"] == "Endoscapes_test"]),
        ("Extreme_FP", merged[merged["error_type"] == "extreme_FP"]),
        ("Extreme_FN", merged[merged["error_type"] == "extreme_FN"]),
    ]:
        gt = sub["c1_gt"].values
        n = len(sub)
        n_pos = int(gt.sum())
        n_neg = int(n - n_pos)
        for tag, rname in [
            ("C", "Junior Surgeon (C, Independent)"),
            ("E", "Senior Surgeon (E, AI-Assisted)"),
            ("LLM", "Multimodal LLM (D/A, Independent)"),
        ]:
            pred = sub[f"c1_{tag}"].values
            tp = int(np.sum((pred == 1) & (gt == 1)))
            tn = int(np.sum((pred == 0) & (gt == 0)))
            fp = int(np.sum((pred == 1) & (gt == 0)))
            fn = int(np.sum((pred == 0) & (gt == 1)))
            po, k = cohen_kappa(pred, gt)
            sens = tp / n_pos if n_pos > 0 else np.nan
            spec = tn / n_neg if n_neg > 0 else np.nan
            gt_rows.append({
                "scope": scope_name,
                "n_frames": n,
                "gt_c1_pos": n_pos,
                "rater": rname,
                "rater_c1_pos": int(pred.sum()),
                "TP": tp,
                "TN": tn,
                "FP": fp,
                "FN": fn,
                "accuracy": round(po, 4),
                "sensitivity_vs_gt": round(sens, 4) if not np.isnan(sens) else None,
                "specificity_vs_gt": round(spec, 4) if not np.isnan(spec) else None,
                "kappa_vs_gt": round(k, 4),
                "mean_confidence": round(float(sub[f"conf_{tag}"].mean()), 2),
            })
    gt_df = pd.DataFrame(gt_rows)
    gt_df.to_csv(OUT_DIR / "table_unblinded_vs_official_gt.csv", index=False, encoding="utf-8-sig")

    # 3. Failure attribution breakdown by cohort and error_type for each rater
    attr_rows = []
    for cohort_name, sub_c in [
        ("All_60", merged),
        ("SAGES_test", merged[merged["cohort"] == "SAGES_test"]),
        ("Endoscapes_test", merged[merged["cohort"] == "Endoscapes_test"]),
    ]:
        for err_type, sub in [
            ("All", sub_c),
            ("extreme_FP", sub_c[sub_c["error_type"] == "extreme_FP"]),
            ("extreme_FN", sub_c[sub_c["error_type"] == "extreme_FN"]),
        ]:
            n = len(sub)
            for tag, rname in [("E", "Senior_E"), ("C", "Junior_C"), ("LLM", "LLM_D")]:
                vc = sub[f"cat_{tag}"].value_counts().to_dict()
                row = {"cohort": cohort_name, "error_type": err_type, "n": n, "rater": rname}
                for cid in range(6):
                    cnt = int(vc.get(cid, 0))
                    row[f"cat{cid}_n"] = cnt
                    row[f"cat{cid}_pct"] = round(100.0 * cnt / n, 1) if n > 0 else 0.0
                attr_rows.append(row)
    attr_df = pd.DataFrame(attr_rows)
    attr_df.to_csv(OUT_DIR / "table_failure_attribution_breakdown.csv", index=False, encoding="utf-8-sig")

    # 4. Print rich console summary
    print("=== 1. Cohort x Error Type Breakdown (Official Key) ===")
    print(pd.crosstab(merged["cohort"], merged["error_type"], margins=True))
    print("\n=== 2. Inter-Rater Agreement ===")
    print(agree_df.to_string(index=False))
    print("\n=== 3. Raters vs Official Dataset C1 Ground Truth ===")
    print(gt_df.to_string(index=False))
    print("\n=== 4. Failure Attribution (Senior E vs Junior C vs LLM D) ===")
    print(attr_df[attr_df["cohort"] != "All_60"].to_string(index=False))
    print("\n=== 5. All_60 Failure Attribution by Error Type ===")
    print(attr_df[attr_df["cohort"] == "All_60"].to_string(index=False))

    # 5. Save audit manifest
    manifest = {
        "inputs": {
            "key": {"path": str(KEY_PATH), "sha256": sha256_file(KEY_PATH)},
            "locked_C": {"path": str(p_c), "sha256": sha256_file(p_c), "role": "Junior Surgeon (Independent)"},
            "locked_E": {"path": str(p_e), "sha256": sha256_file(p_e), "role": "Senior Surgeon (AI-Assisted Review)"},
            "locked_D": {"path": str(p_d), "sha256": sha256_file(p_d), "role": "Multimodal LLM Carbon (Independent; exact duplicate of locked_A)"},
            "locked_A_deduplicated": {"path": str(p_a), "sha256": sha256_file(p_a), "note": "Identical to locked_D; excluded from duplicate counting"},
        },
        "outputs": {
            f.name: sha256_file(f)
            for f in sorted(OUT_DIR.glob("*.csv"))
        },
    }
    with (OUT_DIR / "audit_manifest_unblinded_60.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
