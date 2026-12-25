"""Pure-CPU Cross-Procedure Temporal Audit on Cataract-1K (JHU Scientific Data 2026,
doi:10.7281/T1ZZX1NJ).

Evaluates 4 external published models (GLSFormer, JEPA, MAEattn, MAEfull) + a strictly
causal elapsed-time-only baseline (fit ONLY on the 181 official train videos) on the
91 official held-out test videos across all 10 active cataract surgical steps (classes 1..10)
and background (class 0), using 1-Hz frames (frame % 30 == 1, 1 frame/sec) and 5-second
elapsed-time strata for Same-Time AUROC + B=2000 case-level bootstrap (seed=20261205).
"""
from pathlib import Path
import sys, json, hashlib, time
import numpy as np
import pandas as pd

ROOT = Path(r"D:\codex\胆道镜模型")
RAW = Path(r"D:\cataract1k_audit\raw")
OUT_DIR = ROOT / "final_submission_package_20261213" / "extensions_20261213" / "cataract1k_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "cvs_temporal_audit_toolkit"))
from cvs_audit.metrics import global_auroc, same_time_auroc

MODELS = ["GLSFormer", "JEPA", "MAEattn", "MAEfull"]
CLASS_NAMES = {
    0: "Background",
    1: "Side incision",
    2: "Main incision",
    3: "Capsulorhexis",
    4: "Hydrodissection",
    5: "Phacoemulsification",
    6: "Cortical removal",
    7: "Lens insertion",
    8: "OVD removal",
    9: "Wound closure/hydration",
    10: "Viscoelastic injection",
}
ACTIVE_CLASSES = list(range(1, 11))
ALL_COMMON_CLASSES = list(range(0, 11))
B = 2000
SEED = 20261205


def load_split_frames(video_ids, sample_1hz=True):
    """Load aligned frames across all 4 models for given video_ids.
    Strictly exclude unlabeled frames (labels == 99) and rare classes 11/12."""
    ml_root = RAW / "model_labels" / "model_labels"
    rows = []
    skipped_vids = []
    for vid in sorted(video_ids):
        dfs = {}
        ok = True
        for m in MODELS:
            p = ml_root / m / f"{vid}.csv"
            if not p.exists():
                ok = False
                break
            d = pd.read_csv(p)
            if sample_1hz:
                # 30 fps sampled every 6 frames -> frame = 1, 7, 13, 19, 25, 31...
                # Take every 5th row (frame % 30 == 1) -> exact 1.0 Hz
                d = d[d["frame"] % 30 == 1].copy()
            dfs[m] = d
        if not ok:
            skipped_vids.append(vid)
            continue

        base = dfs["GLSFormer"][["video", "frame", "labels"]].copy()
        # Verify identical frames & labels across all 4 models
        for m in MODELS[1:]:
            if len(dfs[m]) != len(base) or not np.array_equal(dfs[m]["frame"].to_numpy(), base["frame"].to_numpy()):
                # Inner align on frame if minor length difference
                common = set(base["frame"]).intersection(set(dfs[m]["frame"]))
                base = base[base["frame"].isin(common)].copy()
        for m in MODELS:
            dm = dfs[m]
            dm = dm[dm["frame"].isin(base["frame"])].sort_values("frame").reset_index(drop=True)
            dfs[m] = dm
        base = base.sort_values("frame").reset_index(drop=True)

        # Verify ground-truth labels match across models
        for m in MODELS[1:]:
            assert np.array_equal(base["labels"].to_numpy(), dfs[m]["labels"].to_numpy()), f"Label mismatch in {vid} {m}"

        # Keep only manually annotated frames in common classes 0..10 (exclude 99 and 11, 12)
        mask = base["labels"].isin(ALL_COMMON_CLASSES).to_numpy()
        if mask.sum() == 0:
            skipped_vids.append(vid)
            continue

        sub = base.loc[mask].copy()
        sub["sec"] = (sub["frame"] - 1) / 30.0
        sub["time_bin5"] = (np.floor(sub["sec"] / 5.0) * 5).astype(int)
        for m in MODELS:
            dm = dfs[m].loc[mask]
            for c in ALL_COMMON_CLASSES:
                sub[f"{m}_p{c}"] = dm[f"prob{c}"].to_numpy(dtype=np.float32)
        rows.append(sub)

    full = pd.concat(rows, ignore_index=True)
    return full, skipped_vids


def fast_weighted_auc_and_same_time(y, s, t, cid, W):
    """Exact vectorized Global AUROC, pair-weighted Same-Time AUROC, and G across B draws."""
    B_draws = W.shape[0]
    # Global
    order = np.argsort(s, kind="mergesort")
    s_o, y_o, c_o = s[order], y[order], cid[order]
    starts = np.r_[0, np.flatnonzero(np.diff(s_o)) + 1]
    pw = W[:, c_o]
    pos = np.add.reduceat(pw * y_o, starts, axis=1)
    neg = np.add.reduceat(pw * (1 - y_o), starts, axis=1)
    g_num = (pos * (np.cumsum(neg, axis=1) - 0.5 * neg)).sum(axis=1)
    g_den = pos.sum(axis=1) * neg.sum(axis=1)
    g_vals = np.divide(g_num, g_den, out=np.full(B_draws, np.nan), where=g_den > 0)

    # Same-Time (exact pair-weighted across strata)
    st_num = np.zeros(B_draws, dtype=np.float64)
    st_den = np.zeros(B_draws, dtype=np.float64)
    for tv in np.unique(t):
        m = t == tv
        yt = y[m]
        if yt.sum() == 0 or (1 - yt).sum() == 0:
            continue
        st_s, ct = s[m], cid[m]
        o = np.argsort(st_s, kind="mergesort")
        so, yo, co = st_s[o], yt[o], ct[o]
        sts = np.r_[0, np.flatnonzero(np.diff(so)) + 1]
        pwt = W[:, co]
        pt = np.add.reduceat(pwt * yo, sts, axis=1)
        nt = np.add.reduceat(pwt * (1 - yo), sts, axis=1)
        st_num += (pt * (np.cumsum(nt, axis=1) - 0.5 * nt)).sum(axis=1)
        st_den += pt.sum(axis=1) * nt.sum(axis=1)
    st_vals = np.divide(st_num, st_den, out=np.full(B_draws, np.nan), where=st_den > 0)
    return g_vals, st_vals, g_vals - st_vals


def main():
    t0 = time.time()
    sp = pd.read_csv(RAW / "cataract1k_splits.csv")
    train_vids = sp[sp["split"] == "train"]["video_id"].tolist()
    test_vids = sp[sp["split"] == "test"]["video_id"].tolist()
    print(f"Splits: train={len(train_vids)}, test={len(test_vids)}")

    # 1. Fit strictly causal elapsed-time-only prior on official 181 train videos
    # (5-second elapsed time bins, Laplace +1 smoothing, fallback to marginal beyond max train bin)
    train_df, tr_skip = load_split_frames(train_vids, sample_1hz=True)
    test_df, te_skip = load_split_frames(test_vids, sample_1hz=True)
    print(f"Loaded 1-Hz annotated frames (classes 0..10): train={len(train_df)} ({train_df['video'].nunique()} vids, skipped={len(tr_skip)}), test={len(test_df)} ({test_df['video'].nunique()} vids, skipped={len(te_skip)})")

    # Verify zero NaNs in model probabilities on test_df
    for m in MODELS:
        for c in ALL_COMMON_CLASSES:
            assert np.isfinite(test_df[f"{m}_p{c}"]).all(), f"NaN in {m}_p{c}"

    # Fit Time-Only prior on train_df (5-second elapsed time bins)
    ct = pd.crosstab(train_df["time_bin5"], train_df["labels"]).reindex(columns=ALL_COMMON_CLASSES, fill_value=0)
    probs_by_bin = (ct + 1.0).div((ct + 1.0).sum(axis=1), axis=0)
    marginal = (train_df["labels"].value_counts().reindex(ALL_COMMON_CLASSES, fill_value=0) + 1.0)
    marginal = marginal / marginal.sum()

    t_bins = test_df["time_bin5"].to_numpy()
    for c in ALL_COMMON_CLASSES:
        col_map = probs_by_bin[c].to_dict()
        test_df[f"TimeOnly_p{c}"] = np.array([col_map.get(b, float(marginal[c])) for b in t_bins], dtype=np.float32)

    all_models = ["TimeOnly"] + MODELS
    vids_sorted = sorted(test_df["video"].unique())
    n_cases = len(vids_sorted)
    vid_to_idx = {v: i for i, v in enumerate(vids_sorted)}
    cid = test_df["video"].map(vid_to_idx).to_numpy(dtype=int)
    t_arr = test_df["time_bin5"].to_numpy()

    # Build bootstrap weight matrix (row 0 = full sample point estimate, rows 1..B = draws)
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, n_cases, size=(B, n_cases))
    W = np.vstack([np.ones(n_cases, dtype=np.float64), *[np.bincount(r, minlength=n_cases).astype(np.float64) for r in draws]])

    # Evaluate per-class (1..10 active steps + 0 background) and macro-average across 10 active steps
    per_step_rows = []
    macro_store = {m: {"g": [], "st": [], "gap": []} for m in all_models}

    for c in ALL_COMMON_CLASSES:
        y = (test_df["labels"].to_numpy() == c).astype(np.int32)
        n_pos = int(y.sum())
        n_pos_cases = int(test_df.loc[y == 1, "video"].nunique())
        for m in all_models:
            s = test_df[f"{m}_p{c}"].to_numpy(dtype=np.float64)
            gv, stv, gapv = fast_weighted_auc_and_same_time(y, s, t_arr, cid, W)
            # Verify point estimate against toolkit on first active class
            if c == 1 and m == "GLSFormer":
                assert abs(gv[0] - global_auroc(y, s)) < 1e-10
                st_ref = same_time_auroc(y, s, t_arr)
                st_ref_v = st_ref["same_time_auroc"] if isinstance(st_ref, dict) else st_ref
                assert abs(stv[0] - st_ref_v) < 1e-10
            if c in ACTIVE_CLASSES:
                macro_store[m]["g"].append(gv)
                macro_store[m]["st"].append(stv)
                macro_store[m]["gap"].append(gapv)

            def ci95(arr):
                v = arr[1:]
                v = v[np.isfinite(v)]
                lo, hi = np.percentile(v, [2.5, 97.5])
                return float(arr[0]), float(lo), float(hi)

            gp, glo, ghi = ci95(gv)
            sp_, slo, shi = ci95(stv)
            gap_p, gap_lo, gap_hi = ci95(gapv)
            per_step_rows.append({
                "class_id": c, "step_name": CLASS_NAMES[c], "model": m,
                "cases": n_cases, "pos_cases": n_pos_cases, "frames": len(y), "pos_frames": n_pos,
                "global_auroc": gp, "global_lo": glo, "global_hi": ghi,
                "same_time_auroc": sp_, "same_time_lo": slo, "same_time_hi": shi,
                "gap_G": gap_p, "gap_lo": gap_lo, "gap_hi": gap_hi,
            })

    # Macro-average across the 10 active surgical steps (classes 1..10)
    macro_rows = []
    for m in all_models:
        g_mat = np.nanmean(np.vstack(macro_store[m]["g"]), axis=0)
        st_mat = np.nanmean(np.vstack(macro_store[m]["st"]), axis=0)
        gap_mat = g_mat - st_mat

        def ci95(arr):
            v = arr[1:]
            lo, hi = np.percentile(v[np.isfinite(v)], [2.5, 97.5])
            return float(arr[0]), float(lo), float(hi)

        gp, glo, ghi = ci95(g_mat)
        sp_, slo, shi = ci95(st_mat)
        gap_p, gap_lo, gap_hi = ci95(gap_mat)
        macro_rows.append({
            "model": m, "cases": n_cases, "frames": len(test_df), "n_active_steps": len(ACTIVE_CLASSES),
            "macro_global_auroc": gp, "macro_global_lo": glo, "macro_global_hi": ghi,
            "macro_same_time_auroc": sp_, "macro_same_time_lo": slo, "macro_same_time_hi": shi,
            "macro_gap_G": gap_p, "macro_gap_lo": gap_lo, "macro_gap_hi": gap_hi,
        })

    df_step = pd.DataFrame(per_step_rows)
    df_macro = pd.DataFrame(macro_rows)
    df_step.to_csv(OUT_DIR / "cataract1k_per_step_audit.csv", index=False, encoding="utf-8-sig")
    df_macro.to_csv(OUT_DIR / "cataract1k_macro10_audit.csv", index=False, encoding="utf-8-sig")

    # Check step-level ranking flips among the 4 neural models (Global vs Same-Time)
    flips = []
    for c in ACTIVE_CLASSES:
        sub = df_step[(df_step["class_id"] == c) & (df_step["model"].isin(MODELS))]
        r_g = sub.sort_values("global_auroc", ascending=False)["model"].tolist()
        r_s = sub.sort_values("same_time_auroc", ascending=False)["model"].tolist()
        flips.append({
            "class_id": c, "step_name": CLASS_NAMES[c],
            "global_rank": " > ".join(r_g),
            "same_time_rank": " > ".join(r_s),
            "top1_changed": r_g[0] != r_s[0],
            "any_rank_changed": r_g != r_s,
        })
    df_flips = pd.DataFrame(flips)
    df_flips.to_csv(OUT_DIR / "cataract1k_rank_comparison.csv", index=False, encoding="utf-8-sig")

    receipt = {
        "source_zip_sha256": hashlib.sha256(Path(r"C:\Users\hsx\Downloads\doi-10.7281-t1zzx1nj.zip").read_bytes()).hexdigest(),
        "train_cases": int(train_df["video"].nunique()),
        "test_cases": n_cases,
        "test_frames_1hz": len(test_df),
        "bootstrap_B": B,
        "seed": SEED,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (OUT_DIR / "cataract1k_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")

    print("\n=== CATARACT-1K MACRO-10 ACTIVE STEPS (91 HELD-OUT TEST VIDEOS, 1 Hz) ===")
    print(df_macro[["model", "macro_global_auroc", "macro_same_time_auroc", "macro_gap_G", "macro_gap_lo", "macro_gap_hi"]].round(4).to_string(index=False))

    print("\n=== PER-STEP GAP G (TimeOnly vs GLSFormer vs JEPA vs MAEfull) ===")
    piv_g = df_step[df_step["class_id"].isin(ACTIVE_CLASSES)].pivot(index="step_name", columns="model", values="gap_G")[["TimeOnly", "GLSFormer", "JEPA", "MAEattn", "MAEfull"]]
    print(piv_g.round(4).to_string())

    print("\n=== RANKING COMPARISON (GLOBAL vs SAME-TIME) ===")
    print(df_flips[["step_name", "global_rank", "same_time_rank", "any_rank_changed"]].to_string(index=False))


if __name__ == "__main__":
    main()
