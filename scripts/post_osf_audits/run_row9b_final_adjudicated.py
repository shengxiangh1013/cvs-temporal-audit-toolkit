#!/usr/bin/env python3
"""
FINAL Adjudicated Row 9b Analysis (Dual-Surgeon Independent Review + 14-Case Consensus Adjudication).
Pure CPU, strictly read-only on frozen OSF-locked predictions.
"""
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, r"d:\codex\胆道镜模型\post_osf_scripts")
from run_row9b_endoscapes_clip_anchor import (
    B_BOOT,
    SEED,
    WINDOWS,
    eval_window_suite,
    load_model_scores,
    sha256_file,
)


def main():
    t0 = time.time()
    out = Path(r"d:\codex\胆道镜模型\results_gpt_addons\row9b_endoscapes_clip_anchor")
    dual = pd.read_csv(out / "endoscapes_clip_anchor_dual_surgeon_40.csv")
    adj = pd.read_csv(out / "adjudication_14_discrepancies_confirmed.csv")
    adj_map = adj.set_index("case_id").to_dict(orient="index")

    rows = []
    for _, r in dual.iterrows():
        cid = int(r["case_id"])
        if cid in adj_map:
            ar = adj_map[cid]
            ver = str(ar["adjudicated_verifiable"]).strip().lower()
            raw_ts = ar["adjudicated_first_clip_timestamp_s"]
            ts = float(raw_ts) if ver == "yes" and pd.notna(raw_ts) and str(raw_ts).strip() != "" else np.nan
            ev = ar["adjudicated_evidence_reference"] if pd.notna(ar["adjudicated_evidence_reference"]) else ""
            note = ar["adjudication_notes"] if pd.notna(ar["adjudication_notes"]) else ""
        else:
            ver = str(r["surgeon_a_verifiable"]).strip().lower()
            ts = float(r["surgeon_a_first_clip_timestamp_s"]) if ver == "yes" else np.nan
            ev = r["surgeon_a_evidence_reference"] if pd.notna(r["surgeon_a_evidence_reference"]) else ""
            note = (
                "Exact dual-surgeon agreement (0s diff)"
                if ver == "yes"
                else "Both surgeons confirmed unverifiable (initial clip attempt failed)"
            )
        rows.append({
            "case_id": cid,
            "first_frame_id": int(r["first_frame_id"]),
            "last_frame_id": int(r["last_frame_id"]),
            "surgeon_a_first_clip_timestamp_s": r["surgeon_a_first_clip_timestamp_s"],
            "surgeon_a_verifiable": r["surgeon_a_verifiable"],
            "surgeon_a_evidence_reference": r["surgeon_a_evidence_reference"],
            "surgeon_b_first_clip_timestamp_s": r["surgeon_b_first_clip_timestamp_s"],
            "surgeon_b_verifiable": r["surgeon_b_verifiable"],
            "surgeon_b_evidence_reference": r["surgeon_b_evidence_reference"],
            "adjudicated_first_clip_timestamp_s": ts,
            "adjudicated_verifiable": ver,
            "adjudicated_evidence_reference": ev,
            "adjudication_notes": note,
        })

    final_anc = pd.DataFrame(rows)
    final_anc_path = out / "endoscapes_clip_anchor_FINAL_ADJUDICATED_40.csv"
    final_anc.to_csv(final_anc_path, index=False, encoding="utf-8-sig")

    tl = pd.read_csv(r"d:\codex\胆道镜模型\final_results\06_predictions\primary_osf_locked\endoscapes_test_timeline.csv")
    mdfs, mpaths = load_model_scores()
    mnames = list(mdfs.keys())
    df = tl.copy()
    for _, v in mdfs.items():
        df = df.merge(v, on=["case_id", "frame_id"], how="left", validate="one_to_one")
    assert len(df) == len(tl)

    ver = final_anc[final_anc["adjudicated_verifiable"] == "yes"].copy()
    ver["first_s"] = ver["first_frame_id"] / 25.0
    ver["last_s"] = ver["last_frame_id"] / 25.0
    ver["clip_s"] = ver["adjudicated_first_clip_timestamp_s"].astype(float)
    ver["offset_s"] = ver["last_s"] - ver["clip_s"]
    ver["pre_clip_span_s"] = ver["clip_s"] - ver["first_s"]

    unver_ids = final_anc[final_anc["adjudicated_verifiable"] != "yes"]["case_id"].tolist()
    print("=== FINAL ADJUDICATED ANCHOR SUMMARY (N=40) ===", flush=True)
    print(f"Verifiable: {len(ver)}/40 ({100*len(ver)/40:.1f}%), Unverifiable: {len(unver_ids)}/40 ({unver_ids})", flush=True)
    print(
        f"Offset (last_s - clip_s): median={ver['offset_s'].median():.1f}s, "
        f"IQR=[{ver['offset_s'].quantile(0.25):.1f}, {ver['offset_s'].quantile(0.75):.1f}]s, "
        f"min={ver['offset_s'].min():.1f}s, max={ver['offset_s'].max():.1f}s",
        flush=True,
    )

    df_ver = df.merge(ver[["case_id", "clip_s", "pre_clip_span_s"]], on="case_id", how="inner")
    df_ver["t_before_clip"] = df_ver["clip_s"] - df_ver["time_seconds"]
    n_post = int((df_ver["t_before_clip"] < 0).sum())
    df_pre = df_ver[df_ver["t_before_clip"] >= 0].copy()
    print(
        f"Frames in {len(ver)} adjudicated cases: total={len(df_ver)}, "
        f"post-clip excluded={n_post}, pre-clip retained={len(df_pre)}",
        flush=True,
    )

    w_all, p_all = eval_window_suite(df_pre, mnames, f"FINAL_Adjudicated_{len(ver)}", WINDOWS)
    w_all.to_csv(out / "row9b_FINAL_adjudicated_37.csv", index=False, encoding="utf-8-sig")

    common_ids = sorted(ver[ver["pre_clip_span_s"] >= 180]["case_id"].tolist())
    df_com = df_pre[df_pre["case_id"].isin(common_ids)].copy()
    w_com, p_com = eval_window_suite(df_com, mnames, f"FINAL_Common_180s_{len(common_ids)}", [180, 120, 90, 60, 30])
    w_com.to_csv(out / "row9b_FINAL_common_180s.csv", index=False, encoding="utf-8-sig")

    pd.concat([p_all, p_com], ignore_index=True).to_csv(
        out / "row9b_FINAL_pairwise_bootstrap.csv", index=False, encoding="utf-8-sig"
    )

    cols = [
        "window", "n_cases", "n_frames", "c1_pos_rate_pct", "model",
        "global_c1_auroc", "sametime_5s_auroc", "delta_inflation", "rank_primary5", "kendall_tau_vs_ref",
    ]
    print("\n=== FINAL ADJUDICATED 37 CASES ===", flush=True)
    print(
        w_all[w_all["model"].isin(["DINOv2_Large_336", "ConvNeXt_Base_384", "EndoViT_Standard", "EndoViT_IPW"])][cols].to_string(index=False),
        flush=True,
    )
    print(f"\n=== FINAL COMMON >=180s COHORT ({len(common_ids)} CASES) ===", flush=True)
    print(
        w_com[w_com["model"].isin(["DINOv2_Large_336", "ConvNeXt_Base_384", "EndoViT_Standard"])][cols].to_string(index=False),
        flush=True,
    )

    manifest = {
        "status": "FINAL_ADJUDICATED",
        "seed": SEED,
        "bootstrap_B": B_BOOT,
        "elapsed_sec": round(time.time() - t0, 2),
        "verifiable_cases": len(ver),
        "unverifiable_case_ids": unver_ids,
        "common_180s_cases": len(common_ids),
        "offset_median_s": float(ver["offset_s"].median()),
        "offset_iqr_s": [float(ver["offset_s"].quantile(0.25)), float(ver["offset_s"].quantile(0.75))],
        "offset_min_s": float(ver["offset_s"].min()),
        "offset_max_s": float(ver["offset_s"].max()),
        "post_clip_frames_excluded": n_post,
        "pre_clip_frames_retained": len(df_pre),
        "inputs": {
            "adjudication_14": sha256_file(out / "adjudication_14_discrepancies_confirmed.csv"),
            "timeline_csv": sha256_file(Path(r"d:\codex\胆道镜模型\final_results\06_predictions\primary_osf_locked\endoscapes_test_timeline.csv")),
            **{f"pred_{k}": sha256_file(v) for k, v in mpaths.items()},
        },
        "outputs": {f.name: sha256_file(f) for f in sorted(out.glob("*FINAL*.csv"))},
    }
    (out / "audit_manifest_row9b_FINAL.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nDone in {round(time.time() - t0, 1)}s!", flush=True)


if __name__ == "__main__":
    main()
