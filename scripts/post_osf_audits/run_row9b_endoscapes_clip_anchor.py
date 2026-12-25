#!/usr/bin/env python3
"""
Row 9b — Endoscapes2023 First-Clip-Anchored Temporal Window Decay,
5s-Bucket Same-Time AUROC, Kendall's Tau, and Bootstrap Rank-Reversal Analysis.
Pure CPU, strictly read-only on frozen OSF-locked predictions.
"""
import hashlib
import json
import shutil
import time
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(r"d:\codex\胆道镜模型")
ANCHOR_SRC = Path(r"D:\endoscapes_clip_anchor_review\endoscapes_clip_anchor_review_completed.csv")
PRED_PRI = ROOT / "final_results" / "06_predictions" / "primary_osf_locked"
PRED_518 = ROOT / "final_results" / "06_predictions" / "sensitivity_amd_518"
OUT_DIR = ROOT / "results_gpt_addons" / "row9b_endoscapes_clip_anchor"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
B_BOOT = 2000
WINDOWS = [None, 180, 120, 90, 60, 30]  # None = all pre-clip frames (t_before_clip >= 0)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fast_auroc(y: np.ndarray, s: np.ndarray) -> float:
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    n = len(s)
    # Fast vectorized average ranks for ties
    diff = np.empty(n + 1, dtype=bool)
    diff[0] = True
    diff[-1] = True
    diff[1:-1] = s_sorted[1:] != s_sorted[:-1]
    idx = np.flatnonzero(diff)
    if len(idx) == n + 1:
        # No ties (99.9% of continuous probability vectors)
        sum_pos_ranks = float(np.flatnonzero(y_sorted).sum() + n1)
    else:
        starts = idx[:-1]
        ends = idx[1:]
        avg_r = 0.5 * (starts + ends - 1) + 1.0
        ranks = np.repeat(avg_r, ends - starts)
        sum_pos_ranks = float(ranks[y_sorted == 1].sum())
    return (sum_pos_ranks - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def same_time_auroc_5s_batch(y: np.ndarray, score_matrix: np.ndarray, bins: np.ndarray):
    """Exact weighted same-time AUROC across 5s buckets for all models at once (M x N)."""
    order = np.argsort(bins, kind="mergesort")
    b_sorted = bins[order]
    y_sorted = y[order]
    M = score_matrix.shape[0]
    S_sorted = score_matrix[:, order]
    splits = np.flatnonzero(b_sorted[1:] != b_sorted[:-1]) + 1
    starts = np.concatenate(([0], splits))
    ends = np.concatenate((splits, [len(b_sorted)]))
    nums = np.zeros(M, dtype=float)
    den = 0.0
    for st, en in zip(starts, ends):
        yb = y_sorted[st:en]
        n1 = int(yb.sum())
        n0 = (en - st) - n1
        if n1 == 0 or n0 == 0:
            continue
        w = float(n1 * n0)
        den += w
        for m_i in range(M):
            nums[m_i] += w * fast_auroc(yb, S_sorted[m_i, st:en])
    if den == 0.0:
        return np.full(M, np.nan), 0.0
    total_pairs = float(y.sum() * (len(y) - y.sum()))
    q_same = den / total_pairs if total_pairs > 0 else 0.0
    return nums / den, q_same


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
    return float((c - d) / denom) if denom > 0 else np.nan


def load_model_scores():
    models = {
        "DINOv2_Large_336": PRED_PRI / "endoscapes_test_DINOv2_Large_logits.csv",
        "ConvNeXt_Base_384": PRED_PRI / "endoscapes_test_ConvNeXt_Base_logits.csv",
        "EndoViT_Standard": PRED_PRI / "endoscapes_test_EndoViT_Standard_logits.csv",
        "EndoViT_IPW": PRED_PRI / "endoscapes_test_EndoViT_IPW_logits.csv",
        "EndoViT_GlobalWeight": PRED_PRI / "endoscapes_test_EndoViT_GlobalWeight_logits.csv",
        "DINOv2_Large_518": PRED_518 / "endoscapes_test_DINOv2_Large_logits.csv",
    }
    dfs = {}
    for name, path in models.items():
        df = pd.read_csv(path)
        c1_col = "c1_prob_cal"
        cvs_col = "complete_cvs_prob_cal"
        dfs[name] = df[["case_id", "frame_id", c1_col, cvs_col]].rename(
            columns={c1_col: f"c1_{name}", cvs_col: f"cvs_{name}"}
        )
    return dfs, models


def eval_window_suite(df_base: pd.DataFrame, model_names: list, suite_label: str, windows: list):
    rng = np.random.default_rng(SEED)
    primary_5 = ["DINOv2_Large_336", "ConvNeXt_Base_384", "EndoViT_Standard", "EndoViT_IPW", "EndoViT_GlobalWeight"]
    window_rows = []
    pair_rows = []
    ref_ranks = None

    for W in windows:
        w_label = "All_pre_clip" if W is None else f"{W}s"
        sub = df_base if W is None else df_base[df_base["t_before_clip"] <= W].copy()
        cases = sorted(sub["case_id"].unique().tolist())
        n_cases = len(cases)
        n_frames = len(sub)
        n_c1_pos = int(sub["c1"].sum())
        n_cvs_pos = int(sub["complete_cvs"].sum())

        # Pre-group indices by case_id for fast case-level bootstrap
        case_groups = [sub.index[sub["case_id"] == cid].to_numpy() for cid in cases]
        pos_map = {idx: i for i, idx in enumerate(sub.index)}
        case_pos = [np.array([pos_map[idx] for idx in grp], dtype=int) for grp in case_groups]

        y_c1 = sub["c1"].to_numpy(dtype=int)
        y_cvs = sub["complete_cvs"].to_numpy(dtype=int)
        bins_5s = np.floor(sub["t_before_clip"].to_numpy(dtype=float) / 5.0).astype(int)

        # Point estimates
        sc1_mat = np.vstack([sub[f"c1_{m}"].to_numpy(dtype=float) for m in model_names])
        scvs_mat = np.vstack([sub[f"cvs_{m}"].to_numpy(dtype=float) for m in model_names])
        st_vec, q_val = same_time_auroc_5s_batch(y_c1, sc1_mat, bins_5s)
        pt_glob = {m: fast_auroc(y_c1, sc1_mat[i]) for i, m in enumerate(model_names)}
        pt_st = {m: float(st_vec[i]) for i, m in enumerate(model_names)}
        pt_q = {m: q_val for m in model_names}
        pt_cvs = {m: fast_auroc(y_cvs, scvs_mat[i]) for i, m in enumerate(model_names)}

        # Rank among primary_5 by Global C1 AUROC (1 = highest)
        order_p5 = sorted(primary_5, key=lambda m: -pt_glob[m])
        rank_map = {m: r + 1 for r, m in enumerate(order_p5)}
        cur_ranks = [rank_map[m] for m in primary_5]
        if ref_ranks is None:
            ref_ranks = cur_ranks
        tau_vs_ref = kendall_tau_b(ref_ranks, cur_ranks)

        # Case-level bootstrap (B=2000)
        M_tot = len(model_names)
        boot_glob_arr = np.full((M_tot, B_BOOT), np.nan)
        boot_st_arr = np.full((M_tot, B_BOOT), np.nan)
        boot_cvs_arr = np.full((M_tot, B_BOOT), np.nan)
        boot_taus = np.full(B_BOOT, np.nan)

        for b in range(B_BOOT):
            sampled_cases = rng.integers(0, n_cases, size=n_cases)
            idx_b = np.concatenate([case_pos[c] for c in sampled_cases])
            yb_c1 = y_c1[idx_b]
            yb_cvs = y_cvs[idx_b]
            bb = bins_5s[idx_b]
            if yb_c1.sum() == 0 or yb_c1.sum() == len(yb_c1):
                continue
            sc1_b = sc1_mat[:, idx_b]
            st_b_vec, _ = same_time_auroc_5s_batch(yb_c1, sc1_b, bb)
            boot_st_arr[:, b] = st_b_vec
            has_cvs = (yb_cvs.sum() > 0) and (yb_cvs.sum() < len(yb_cvs))
            for i in range(M_tot):
                boot_glob_arr[i, b] = fast_auroc(yb_c1, sc1_b[i])
                if has_cvs:
                    boot_cvs_arr[i, b] = fast_auroc(yb_cvs, scvs_mat[i, idx_b])
            p5_scores = boot_glob_arr[:5, b]
            b_order = np.argsort(-p5_scores)
            b_rank = np.empty(5, dtype=float)
            b_rank[b_order] = np.arange(1, 6)
            boot_taus[b] = kendall_tau_b(ref_ranks, b_rank)

        boot_glob = {m: boot_glob_arr[i] for i, m in enumerate(model_names)}
        boot_st = {m: boot_st_arr[i] for i, m in enumerate(model_names)}
        boot_cvs = {m: boot_cvs_arr[i] for i, m in enumerate(model_names)}
        print(f"  [{suite_label}] {w_label} done (n_cases={n_cases}, n_frames={n_frames})", flush=True)

        for m in model_names:
            bg = boot_glob[m][~np.isnan(boot_glob[m])]
            bs = boot_st[m][~np.isnan(boot_st[m])]
            bd = (boot_glob[m] - boot_st[m])
            bd = bd[~np.isnan(bd)]
            bc = boot_cvs[m][~np.isnan(boot_cvs[m])]
            window_rows.append({
                "suite": suite_label,
                "window": w_label,
                "n_cases": n_cases,
                "n_frames": n_frames,
                "c1_pos": n_c1_pos,
                "c1_pos_rate_pct": round(100.0 * n_c1_pos / n_frames, 2) if n_frames else 0.0,
                "cvs_pos": n_cvs_pos,
                "model": m,
                "global_c1_auroc": round(pt_glob[m], 4),
                "global_ci_lo": round(float(np.percentile(bg, 2.5)), 4) if len(bg) else np.nan,
                "global_ci_hi": round(float(np.percentile(bg, 97.5)), 4) if len(bg) else np.nan,
                "sametime_5s_auroc": round(pt_st[m], 4),
                "sametime_ci_lo": round(float(np.percentile(bs, 2.5)), 4) if len(bs) else np.nan,
                "sametime_ci_hi": round(float(np.percentile(bs, 97.5)), 4) if len(bs) else np.nan,
                "delta_inflation": round(pt_glob[m] - pt_st[m], 4),
                "delta_ci_lo": round(float(np.percentile(bd, 2.5)), 4) if len(bd) else np.nan,
                "delta_ci_hi": round(float(np.percentile(bd, 97.5)), 4) if len(bd) else np.nan,
                "q_same_time_pct": round(100.0 * pt_q[m], 2),
                "complete_cvs_auroc": round(pt_cvs[m], 4) if not np.isnan(pt_cvs[m]) else np.nan,
                "rank_primary5": rank_map.get(m, np.nan),
                "kendall_tau_vs_ref": round(tau_vs_ref, 4),
                "boot_tau_mean": round(float(np.nanmean(boot_taus)), 4),
            })

        # Pairwise comparisons & rank reversal frequencies
        key_pairs = [
            ("DINOv2_Large_336", "ConvNeXt_Base_384"),
            ("DINOv2_Large_336", "EndoViT_Standard"),
            ("ConvNeXt_Base_384", "EndoViT_Standard"),
            ("EndoViT_Standard", "EndoViT_IPW"),
            ("EndoViT_IPW", "EndoViT_GlobalWeight"),
            ("DINOv2_Large_518", "DINOv2_Large_336"),
        ]
        for m1, m2 in key_pairs:
            diff_pt = pt_glob[m1] - pt_glob[m2]
            diff_boot = boot_glob[m1] - boot_glob[m2]
            diff_boot = diff_boot[~np.isnan(diff_boot)]
            # Rank reversal: sign opposite to full-window reference sign (or m1 < m2)
            rev_rate = float(np.mean(diff_boot < 0)) if diff_pt >= 0 else float(np.mean(diff_boot > 0))
            st_diff_pt = pt_st[m1] - pt_st[m2]
            st_diff_boot = boot_st[m1] - boot_st[m2]
            st_diff_boot = st_diff_boot[~np.isnan(st_diff_boot)]
            pair_rows.append({
                "suite": suite_label,
                "window": w_label,
                "n_cases": n_cases,
                "pair": f"{m1} vs {m2}",
                "delta_global_auroc": round(diff_pt, 4),
                "delta_global_ci_lo": round(float(np.percentile(diff_boot, 2.5)), 4),
                "delta_global_ci_hi": round(float(np.percentile(diff_boot, 97.5)), 4),
                "boot_rank_reversal_pct": round(100.0 * rev_rate, 2),
                "delta_sametime_auroc": round(st_diff_pt, 4),
                "delta_sametime_ci_lo": round(float(np.percentile(st_diff_boot, 2.5)), 4) if len(st_diff_boot) else np.nan,
                "delta_sametime_ci_hi": round(float(np.percentile(st_diff_boot, 97.5)), 4) if len(st_diff_boot) else np.nan,
                "kendall_tau_vs_ref": round(tau_vs_ref, 4),
            })

    return pd.DataFrame(window_rows), pd.DataFrame(pair_rows)


def main():
    t0 = time.time()
    anchor_dst = OUT_DIR / "endoscapes_clip_anchor_verified_40.csv"
    shutil.copy2(ANCHOR_SRC, anchor_dst)

    anc = pd.read_csv(anchor_dst)
    tl = pd.read_csv(PRED_PRI / "endoscapes_test_timeline.csv")
    model_dfs, model_paths = load_model_scores()
    model_names = list(model_dfs.keys())

    # Merge timeline with all models (strict 1-to-1 on case_id + frame_id)
    df = tl.copy()
    for m, mdf in model_dfs.items():
        df = df.merge(mdf, on=["case_id", "frame_id"], how="left", validate="one_to_one")
    assert len(df) == len(tl), f"Merge row mismatch: {len(df)} != {len(tl)}"

    # Anchor audit stats
    anc["first_s"] = anc["first_frame_id"] / 25.0
    anc["last_s"] = anc["last_frame_id"] / 25.0
    ver = anc[anc["surgeon_a_verifiable"] == "yes"].copy()
    ver["clip_s"] = ver["surgeon_a_first_clip_timestamp_s"].astype(float)
    ver["offset_from_end_s"] = ver["last_s"] - ver["clip_s"]
    ver["pre_clip_span_s"] = ver["clip_s"] - ver["first_s"]

    print("=== 1. Anchor Verification Summary (40 Official Test Cases) ===")
    print(f"Verifiable: {len(ver)}/40 ({100*len(ver)/40:.1f}%), Unverifiable: {40-len(ver)}/40 ({anc[anc['surgeon_a_verifiable']!='yes']['case_id'].tolist()})")
    print(f"Offset (last_frame_s - first_clip_s): median={ver['offset_from_end_s'].median():.1f}s, "
          f"IQR=[{ver['offset_from_end_s'].quantile(0.25):.1f}, {ver['offset_from_end_s'].quantile(0.75):.1f}]s, "
          f"min={ver['offset_from_end_s'].min():.1f}s, max={ver['offset_from_end_s'].max():.1f}s")
    print(f"Pre-clip span (first_clip_s - first_frame_s): median={ver['pre_clip_span_s'].median():.1f}s, "
          f"cases >= 180s: {int((ver['pre_clip_span_s'] >= 180).sum())}/37, "
          f"cases >= 120s: {int((ver['pre_clip_span_s'] >= 120).sum())}/37")

    # Join verified anchors with timeline
    df_ver = df.merge(ver[["case_id", "clip_s", "pre_clip_span_s"]], on="case_id", how="inner")
    df_ver["t_before_clip"] = df_ver["clip_s"] - df_ver["time_seconds"]
    n_post_clip = int((df_ver["t_before_clip"] < 0).sum())
    df_pre = df_ver[df_ver["t_before_clip"] >= 0].copy()
    print(f"Labelled frames in 37 verified cases: total={len(df_ver)}, post-clip excluded={n_post_clip}, pre-clip retained={len(df_pre)}")

    # Suite A: All 37 verified cases across windows
    w_all, p_all = eval_window_suite(df_pre, model_names, "All_Verified_37", WINDOWS)
    w_all.to_csv(OUT_DIR / "row9b_window_decay_all_verified_37.csv", index=False, encoding="utf-8-sig")

    # Suite B: Common complete-coverage >=180s cohort across 180/120/90/60/30s
    common_ids = sorted(ver[ver["pre_clip_span_s"] >= 180]["case_id"].tolist())
    df_common = df_pre[df_pre["case_id"].isin(common_ids)].copy()
    w_com, p_com = eval_window_suite(df_common, model_names, f"Common_180s_Cohort_{len(common_ids)}", [180, 120, 90, 60, 30])
    w_com.to_csv(OUT_DIR / "row9b_window_decay_common_180s_cohort.csv", index=False, encoding="utf-8-sig")

    pairs_all = pd.concat([p_all, p_com], ignore_index=True)
    pairs_all.to_csv(OUT_DIR / "row9b_pairwise_rank_stability_bootstrap.csv", index=False, encoding="utf-8-sig")

    print("\n=== 2. Row 9b Window Decay (All 37 Verified Cases, Primary 5 + 518) ===")
    cols_show = ["window", "n_cases", "n_frames", "c1_pos_rate_pct", "model", "global_c1_auroc", "sametime_5s_auroc", "delta_inflation", "rank_primary5", "kendall_tau_vs_ref"]
    print(w_all[cols_show].to_string(index=False))

    print(f"\n=== 3. Common Complete-Coverage >=180s Cohort ({len(common_ids)} Cases) ===")
    print(w_com[cols_show].to_string(index=False))

    print("\n=== 4. Pairwise ΔAUROC & Bootstrap Rank Reversal (All 37 Verified Cases) ===")
    print(p_all[["window", "pair", "delta_global_auroc", "delta_global_ci_lo", "delta_global_ci_hi", "boot_rank_reversal_pct"]].to_string(index=False))

    elapsed = round(time.time() - t0, 2)
    manifest = {
        "seed": SEED,
        "bootstrap_B": B_BOOT,
        "elapsed_sec": elapsed,
        "anchor_summary": {
            "total_cases": 40,
            "verifiable_cases": len(ver),
            "unverifiable_case_ids": anc[anc["surgeon_a_verifiable"] != "yes"]["case_id"].tolist(),
            "common_180s_cases": len(common_ids),
            "offset_from_end_s_median": float(ver["offset_from_end_s"].median()),
            "offset_from_end_s_iqr": [float(ver["offset_from_end_s"].quantile(0.25)), float(ver["offset_from_end_s"].quantile(0.75))],
            "post_clip_frames_excluded": n_post_clip,
            "pre_clip_frames_retained": len(df_pre),
        },
        "inputs": {
            "anchor_csv": sha256_file(anchor_dst),
            "timeline_csv": sha256_file(PRED_PRI / "endoscapes_test_timeline.csv"),
            **{f"pred_{k}": sha256_file(v) for k, v in model_paths.items()},
        },
        "outputs": {f.name: sha256_file(f) for f in sorted(OUT_DIR.glob("*.csv"))},
    }
    (OUT_DIR / "audit_manifest_row9b.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDone in {elapsed}s. Outputs saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
