"""Step 1: Lock analysis_plan.json, inputs.csv, and hash_audit_comparison.csv.
Strictly read-only on all project assets; never accesses raw SAGES test directories.
"""
from __future__ import annotations
import csv
import hashlib
import json
import os
import platform
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
import sklearn

ROOT = Path(r"D:\codex\胆道镜模型")
OUT = Path(os.environ.get("REAUDIT_OUT", str(ROOT / "Gemini_full_reaudit_20261214_R1")))
CAT_OUT = OUT / "cataract"
OUT.mkdir(parents=True, exist_ok=True)
CAT_OUT.mkdir(parents=True, exist_ok=True)

CAT_ZIP = Path(r"C:\Users\hsx\Downloads\doi-10.7281-t1zzx1nj.zip")
CAT_RAW = Path(r"D:\cataract1k_audit\raw")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_schema(p: Path) -> str:
    if not p.exists() or not p.is_file():
        return "MISSING"
    suf = p.suffix.lower()
    try:
        if suf == ".csv":
            df = pd.read_csv(p, nrows=3)
            return f"CSV cols({len(df.columns)}): " + "|".join(map(str, df.columns[:12])) + ("|..." if len(df.columns) > 12 else "")
        elif suf == ".json":
            obj = json.loads(p.read_text(encoding="utf-8-sig"))
            if isinstance(obj, dict):
                return f"JSON keys({len(obj)}): " + "|".join(list(obj.keys())[:10])
            elif isinstance(obj, list):
                return f"JSON list(len={len(obj)})"
        elif suf in (".md", ".txt", ".py"):
            lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
            return f"{suf[1:].upper()} lines={len(lines)}"
        elif suf in (".zip", ".pdf", ".png"):
            return f"BINARY {suf[1:].upper()}"
    except Exception as exc:
        return f"INSPECT_ERR:{type(exc).__name__}"
    return suf


def build_analysis_plan() -> dict:
    return {
        "schema_version": "1.0.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "auditor": "Gemini Independent Re-Audit Pipeline (Pure CPU, Read-Only on Frozen Assets)",
        "workspace_root": str(ROOT),
        "output_root": str(OUT),
        "strict_boundaries": {
            "cpu_only": True,
            "zero_retraining": True,
            "zero_threshold_retuning": True,
            "no_raw_sages_test_access": True,
            "no_modification_of_frozen_assets": True,
            "no_osf_or_github_modification": True,
            "no_external_upload_or_contact": True,
            "independent_first_then_compare_independent_audit_20261214": True,
        },
        "statistical_definitions": {
            "resampling_unit": "case_id / video_id (whole-case cluster bootstrap with replacement)",
            "bootstrap_B": 2000,
            "bootstrap_rng": "numpy.random.default_rng(20261205)",
            "case_id_sort_order": "ascending lexicographical string sort (identical to integer sort for 3-digit Endoscapes 162..201 and Cataract case_XXXX)",
            "ci_method": "2.5th and 97.5th percentile across finite bootstrap replicates",
            "auroc_ties": "0.5 credit (exact Mann-Whitney U)",
            "same_time_auroc": "exact pair-weighted across time strata (sum_t n1_t*n0_t*AUC_t / sum_t n1_t*n0_t)",
            "pooling_gap_G": "Global AUROC - Same-Time AUROC (computed on unrounded values)",
            "within_case_10s": "per-case mean accuracy among label-changing 10s pairs, then equal-weighted mean across contributing cases (Early+/Late- and Early-/Late+ separately)",
            "exceptions_preserved": {
                "case_proportions": "Wilson 95% CI (scipy.stats.binomtest.proportion_ci(method='wilson'))",
                "monte_carlo_simulation": "2.5th-97.5th simulation percentiles (seed=20261213, R=300, 72 settings = 21,600 draws)",
                "fusion_permutation": "2.5th-97.5th permutation quantiles (2,000 draws each)",
            },
        },
        "module_plans": {
            "module_A_core_cvs": {
                "scope": "Protocol v2.0/v2.1.2 status, SAGES dev/test integrity, H1 primary + 18-bin + Fusion-Image + exact decomposition, H2 windows, H3 4-arm w3/w4, within-10s, vote stratification, Endoscapes 40/37/1690/595/580 & 17/15 sensitivity, Cholec80-CVS 71 cases + 3-timepoint phase note",
                "full_cvs_rule": "per-rater conjunction (C1 & C2 & C3) first, then majority vote (>=2/3)",
            },
            "module_B_third_party_cvs": {
                "models": ["EdgeCVS-5M (DKFZ, MICCAI 2026)", "SwinCVS-Frozen (UCL, IJCARS 2025)", "PercEVA-EVA02-L Stage-1 (Uniandes, SafeSurg 2026)", "PercEVA-Perceiver Stage-2 diagnostic"],
                "checks": ["1:1 case_id+frame_id alignment", "duplicates/missing/non-finite", "mAP on full 40-case Endoscapes vs 37-case Row9b", "3-tier metrics + wc10 + paired 300-case vote diff + window rankings", "weight SHA-256 & overlap provenance"],
                "exclusions_and_labels": {
                    "EdgeCVS_Endoscapes": "Exploratory* (131K pseudo-label pool overlap not fully excluded)",
                    "PercEVA_Stage2_SAGES": "Not executed (0.2 fps locked SAGES test vs 1.0 fps 15-frame requirement)",
                    "PercEVA_Stage2_Endoscapes": "Diagnostic** (cross-seed feature mismatch hypothesis; not primary)",
                },
            },
            "module_C_extensions_and_review": {
                "table_E1": "Independent recomputation of 72 settings x 300 draws (seed=20261213) + closed-form analytical truth + G<=0 boundary + coarse-bin leakage",
                "table_E2": "Independent recomputation of Endoscapes frozen H1 transfer ([5,90]s 580 frames & (0,90]s 595 frames) without refitting",
                "table_E3": "All 30 configs (5 models x spec90/spec95 x k=1/2/3), late-15s strict '>' vs full-90s '>=', tied frames, early-then-match, Wilson CIs + paired bootstrap vs spec90_k1",
                "human_review_60": "Document-only verification of C/E independent review, A/D AI exclusion, 4 initial agree + 56 adjudicated, C2 1 undecided, 28/29 Endoscapes denominators, Cat 1='未清楚显示已分离' (22/60), pre-consensus kappa",
                "compliance_and_lit": "Inventory-only verification of ethics/IRB, licenses, OSF timeline, and 61-paper reading queue (no AI fabrication)",
            },
            "module_D_cataract1k_appendix": {
                "source_zip": str(CAT_ZIP),
                "expected_zip_sha256": "adf3132f841cbd3dfe4feb0a75cdca26b5680fdf77d680ec7a2c32570b12f86d",
                "candidate_time_mappings": ["(frame-1)/30", "(frame-1)/6", "(frame-1)/5"],
                "tolerances_s": [0.0, 0.5, 1.0, 2.0],
                "primary_diagnostic_tol_s": 1.0,
                "tracks": {
                    "A": "Original reproduction: frame % 30 == 1, sec=(frame-1)/30, bin5=floor(sec/5)*5, float32 probs",
                    "B": "Time mapping fix only: same rows as A (frame % 30 == 1), sec=(frame-1)/6, bin5=floor(sec/5)*5, float64 probs",
                    "C": "Revised primary (if supported by manual alignment): all QC-passing rows, sec=(frame-1)/6, bin5=floor(sec/5)*5, float64 probs",
                    "D": "Exclude outlier active points (delta=1s unmatched in manual_annotations) from C test set; shared C train prior",
                    "E": "Exclude entire outlier videos from C test set (not stacked on D); shared C train prior",
                    "F": "Train sensitivity: C test set, exclude train videos lacking manual_annotations CSV (case_2057, case_2177, case_2803) from Time-Only prior",
                    "G": "Exact-second stratum control (G1: integer second strata on C) AND cross-video-only 5s strata control (G2: exclude same-video pairs in 5s strata on C)",
                },
                "active_classes": list(range(1, 11)),
                "background_class": 0,
                "excluded_classes": [11, 12, 99],
                "rank_flip_contrasts": [
                    {"class_id": 3, "step": "Capsulorhexis", "left": "GLSFormer", "right": "MAEfull"},
                    {"class_id": 9, "step": "Wound closure/hydration", "left": "JEPA", "right": "MAEattn"},
                ],
            },
        },
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "sklearn": sklearn.__version__,
        },
    }


def main():
    plan = build_analysis_plan()
    (OUT / "analysis_plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (CAT_OUT / "analysis_plan.json").write_text(
        json.dumps(
            {
                "schema_version": plan["schema_version"],
                "generated_utc": plan["generated_utc"],
                "statistical_definitions": plan["statistical_definitions"],
                "cataract1k_plan": plan["module_plans"]["module_D_cataract1k_appendix"],
                "environment": plan["environment"],
            },
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    records = []
    seen_paths = {}

    def add_record(source_list: str, item_id: str, purpose: str, path: Path, expected_sha: str | None = None, expected_bytes: int | None = None):
        if "test" in [p.lower() for p in path.parts]: raise ValueError("Forbidden raw test path")
        norm = str(path.resolve()) if path.exists() else str(path)
        exists = path.exists() and path.is_file()
        actual_bytes = path.stat().st_size if exists else None
        mtime = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat() if exists else None
        actual_sha = sha256_file(path) if exists else None
        if not exists:
            status = "MISSING"
        elif expected_sha:
            status = "MATCH" if actual_sha.lower() == expected_sha.lower() else "HASH_MISMATCH"
        else:
            status = "RECORDED_NO_REF_HASH"
        if expected_bytes is not None and actual_bytes is not None and actual_bytes != expected_bytes:
            status += "|SIZE_MISMATCH"
        is_dup = norm.lower() in seen_paths
        dup_of = seen_paths.get(norm.lower(), "")
        if not is_dup:
            seen_paths[norm.lower()] = f"{source_list}:{item_id}"
        records.append({
            "source_list": source_list,
            "item_id": item_id,
            "purpose": purpose,
            "path": str(path),
            "exists": exists,
            "expected_bytes": expected_bytes if expected_bytes is not None else "",
            "actual_bytes": actual_bytes if actual_bytes is not None else "",
            "mtime_utc": mtime or "",
            "expected_sha256": expected_sha or "",
            "actual_sha256": actual_sha or "",
            "hash_status": status,
            "is_duplicate_path": is_dup,
            "duplicate_of": dup_of,
            "schema_summary": inspect_schema(path) if not is_dup else "SEE_FIRST_OCCURRENCE",
        })

    # 1. Original 105-item index: Gemini_handover_20261213/结果文件索引.csv
    idx_path = ROOT / "Gemini_handover_20261213" / "结果文件索引.csv"
    idx_df = pd.read_csv(idx_path)
    for _, r in idx_df.iterrows():
        add_record(
            "Index_105",
            str(r["编号"]),
            str(r["用途"]),
            Path(str(r["本地绝对路径"])),
            expected_sha=str(r["SHA256"]).strip(),
            expected_bytes=int(r["字节数"]),
        )

    # 2. cpu_extensions_20261213/SHA256SUMS.txt (19 items)
    cpu_dir = ROOT / "Gemini_handover_20261213" / "cpu_extensions_20261213"
    for i, line in enumerate((cpu_dir / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        h, fn = line.split(None, 1)
        fn = fn.strip()
        add_record("CPU_Ext_19", f"CPU{i:02d}", f"cpu_extensions_20261213/{fn}", cpu_dir / fn, expected_sha=h.strip())

    # 3. Handover 21 items from GPT_Audit_Handover_20261214.md
    ho_path = ROOT / "final_submission_package_20261213" / "extensions_20261213" / "GPT_Audit_Handover_20261214.md"
    fsp_root = ROOT / "final_submission_package_20261213"
    ho_text = ho_path.read_text(encoding="utf-8")
    ho_pattern = re.compile(r"^\|\s*`([^`]+)`\s*\|\s*([\d,]+)\s*\|\s*`([0-9a-fA-F]{64})`\s*\|", re.MULTILINE)
    for i, m in enumerate(ho_pattern.finditer(ho_text), 1):
        rel, bstr, h = m.group(1), m.group(2), m.group(3)
        add_record(
            "Handover_21",
            f"HO{i:02d}",
            f"Handover item {rel}",
            fsp_root / rel,
            expected_sha=h,
            expected_bytes=int(bstr.replace(",", "")),
        )

    # 4. Additional key governance, toolkit, scripts, and Cataract-1K raw inputs
    extra_files = [
        ("Extra_Gov", "G01", "Minimal Reporting Checklist v2 Final", fsp_root / "CVS_Temporal_AI_Minimal_Reporting_Checklist_v2_Final.md", None),
        ("Extra_Gov", "G02", "GPT Audit Handover 20261214", ho_path, None),
        ("Extra_Gov", "G03", "Handover summary md", ROOT / "Gemini_handover_20261213" / "CVS_Gemini_设计与结果.md", None),
        ("Extra_Gov", "G04", "Handover 105 index csv", idx_path, None),
        ("Extra_Gov", "G05", "Toolkit metrics.py", ROOT / "cvs_temporal_audit_toolkit" / "cvs_audit" / "metrics.py", None),
        ("Extra_Gov", "G06", "Row9b frame_flow.csv", ROOT / "results_warning_review_v1/surgeon_work_20261212/Row9b_anchor_20261213/consensus_row9b_v1/frame_flow.csv", None),
        ("Extra_Gov", "G07", "Row9b anchors_consensus_40.csv", ROOT / "results_warning_review_v1/surgeon_work_20261212/Row9b_anchor_20261213/consensus_row9b_v1/anchors_consensus_40.csv", "13b4794f375ec3bf0ee50d21e0b9f9ba95707c0eeda5dfdcf94ed92f596ecc35"),
        ("Extra_Gov", "G08", "SAGES dev manifest", ROOT / "drive_mirror/MyDrive/CVS_Audit_v2/02_preprocessing/pre_gpu_audit/seed42_dev/01_data_manifest/sages_train_manifest.csv", "a05d56e75caee0d91c111b50260a292ad4e9eb84ad2ee2f94911d36dce749ea3"),
        ("Extra_Scripts", "SC01", "post_osf run_third_party_cvs_audit.py", ROOT / "post_osf_scripts" / "run_third_party_cvs_audit.py", None),
        ("Extra_Scripts", "SC02", "post_osf audit_perceva_local.py", ROOT / "post_osf_scripts" / "audit_perceva_local.py", None),
        ("Extra_Scripts", "SC03", "post_osf run_cataract1k_cross_procedure_audit.py", ROOT / "post_osf_scripts" / "run_cataract1k_cross_procedure_audit.py", None),
        ("Extra_Scripts", "SC04", "post_osf plot_extension_figures_media.py", ROOT / "post_osf_scripts" / "plot_extension_figures_media.py", None),
        ("Extra_Scripts", "SC05", "post_osf plot_fig_ext4_third_party.py", ROOT / "post_osf_scripts" / "plot_fig_ext4_third_party.py", None),
        ("Extra_Scripts", "SC06", "post_osf plot_fig_ext5_cataract1k.py", ROOT / "post_osf_scripts" / "plot_fig_ext5_cataract1k.py", None),
        ("Cataract_Raw", "CAT00", "JHU Cataract-1K official zip", CAT_ZIP, "adf3132f841cbd3dfe4feb0a75cdca26b5680fdf77d680ec7a2c32570b12f86d"),
        ("Cataract_Raw", "CAT01", "Extracted cataract1k_splits.csv", CAT_RAW / "cataract1k_splits.csv", None),
        ("Cataract_Raw", "CAT02", "Extracted ACTION_LABEL_NAMES.txt", CAT_RAW / "ACTION_LABEL_NAMES.txt", None),
        ("Cataract_Raw", "CAT03", "Extracted manual_annotations.zip", CAT_RAW / "manual_annotations.zip", None),
        ("Cataract_Raw", "CAT04", "Extracted model_labels.zip", CAT_RAW / "model_labels.zip", None),
        ("Cataract_Raw", "CAT05", "Extracted README.md", CAT_RAW / "README.md", None),
        ("Cataract_Raw", "CAT06", "Extracted scripts.zip", CAT_RAW / "scripts.zip", None),
    ]
    for sl, iid, purp, p, h in extra_files:
        add_record(sl, iid, purp, p, expected_sha=h)

    # 5. Uncovered files audit in extensions_20261213/figures (PNGs not in Handover_21) & third_party_audit
    ext_fig_dir = fsp_root / "extensions_20261213" / "figures"
    for p in sorted(ext_fig_dir.glob("*.png")):
        add_record("Uncovered_Ext_PNG", p.stem, "PNG companion not hashed in Handover_21", p, None)
    tp_aud_dir = fsp_root / "extensions_20261213" / "third_party_audit"
    for fn in ["third_party_three_tier_audit.csv", "third_party_window_sensitivity.csv", "third_party_audit_summary.json"]:
        p = tp_aud_dir / fn
        if p.exists():
            add_record("Uncovered_TP_Intermediate", fn, "Pre-merge third_party_audit file not in Handover_21", p, None)

    # Check local third-party model binaries if present (without broad recursive scan)
    for label, p in [
        ("Local_Bin_PercEVA_Zip", Path(r"C:\Users\hsx\Downloads\perceva_cvs_weights_v1 (1).zip")),
        ("Local_Bin_PercEVA_SAGES_S1", Path(r"D:\perceva_cvs_transfer\sages2024\eva02_encoder\best_eva02_enc_cvs.pt")),
        ("Local_Bin_PercEVA_Endo_S1", Path(r"D:\perceva_cvs_transfer\endoscapes2023\eva02_encoder\model.safetensors")),
        ("Local_Bin_PercEVA_Endo_S2", Path(r"D:\perceva_cvs_transfer\endoscapes2023\perceiver\best\checkpoint-109\model.safetensors")),
    ]:
        add_record("Local_Model_Binaries", label, "Local third-party weight archive/binary check", p, None)

    df = pd.DataFrame(records)
    df.to_csv(OUT / "inputs.csv", index=False, encoding="utf-8-sig")

    # Save Cataract-specific input_manifest.csv
    cat_df = df[df["source_list"].isin(["Cataract_Raw"]) | df["path"].str.contains("cataract1k", case=False, na=False)].copy()
    cat_df.to_csv(CAT_OUT / "input_manifest.csv", index=False, encoding="utf-8-sig")

    # Summary comparison table by source_list
    summ = (
        df.groupby(["source_list", "hash_status"])
        .size()
        .reset_index(name="file_count")
        .sort_values(["source_list", "hash_status"])
    )
    summ.to_csv(OUT / "hash_audit_comparison.csv", index=False, encoding="utf-8-sig")

    print("=== STEP 1: INPUT & HASH AUDIT SUMMARY ===")
    print(summ.to_string(index=False))
    mismatches = df[df["hash_status"].str.contains("MISMATCH|MISSING", na=False)]
    if len(mismatches):
        print("\n=== MISMATCH / MISSING ITEMS ===")
        print(mismatches[["source_list", "item_id", "path", "hash_status"]].to_string(index=False))
    else:
        print("\nALL EXPECTED FILES EXIST AND MATCH SHA-256 100%!")
    print(f"\nTotal rows in inputs.csv: {len(df)} (unique paths: {(~df['is_duplicate_path']).sum()}, duplicates across lists: {df['is_duplicate_path'].sum()})")


if __name__ == "__main__":
    main()
