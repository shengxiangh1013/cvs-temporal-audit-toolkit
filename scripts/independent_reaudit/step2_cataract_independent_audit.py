"""Step 2: Independent Pure-CPU Audit & Recomputation of Cataract-1K (Tracks A-G).
Reads directly from the official JHU archive (doi-10.7281-t1zzx1nj.zip), verifies
extracted copies, performs full timeline alignment diagnostics, independently discovers
outliers, computes Tracks A/B/C/D/E/F/G1/G2 with whole-case B=2000 bootstrap
(seed=20261205), paired contrasts, rank-flip stability, and an independent
sklearn + direct stratified Mann-Whitney cross-implementation check.
"""
from __future__ import annotations
import hashlib
import io
import json
import os
import time
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(r"D:\codex\胆道镜模型")
OUT = Path(os.environ.get("REAUDIT_OUT", str(ROOT / "Gemini_full_reaudit_20261214_R1")))
CAT_OUT = OUT / "cataract"
CAT_OUT.mkdir(parents=True, exist_ok=True)

CAT_ZIP = Path(r"C:\Users\hsx\Downloads\doi-10.7281-t1zzx1nj.zip")
CAT_RAW = Path(r"D:\cataract1k_audit\raw")

MODELS = ["GLSFormer", "JEPA", "MAEattn", "MAEfull"]
ALL_MODELS = ["TimeOnly"] + MODELS
ACTIVE_CLASSES = list(range(1, 11))
COMMON_CLASSES = list(range(0, 11))
B = 2000
SEED = 20261205


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def parse_action_names(text: str) -> tuple[dict[int, str], dict[str, int]]:
    id_to_name = {}
    name_to_id = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or "=" not in line:
            continue
        k, v = line.split("=", 1)
        cid = int(k.strip().strip('"'))
        name = v.strip().strip('"')
        id_to_name[cid] = name
        name_to_id[name] = cid
    return id_to_name, name_to_id


def make_weights(n_cases: int, B_draws: int = B, seed: int = SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_cases, size=(B_draws, n_cases))
    W = np.empty((B_draws + 1, n_cases), dtype=np.float64)
    W[0] = 1.0
    for b in range(B_draws):
        W[b + 1] = np.bincount(draws[b], minlength=n_cases)
    return W


def weighted_auc_vec(y: np.ndarray, s: np.ndarray, cid: np.ndarray, W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact tie-aware (0.5) weighted U numerator and pair denominator for all B+1 draws
    via exact N x N case-pair accumulation (P_grp.T @ cum_N) + BLAS matrix products."""
    n_cases = W.shape[1]
    order = np.argsort(s, kind="mergesort")
    so = s[order]
    yo = y[order]
    co = cid[order]
    # Group identical scores (ties get 0.5 credit)
    is_new = np.empty(len(so), dtype=bool)
    is_new[0] = True
    is_new[1:] = so[1:] != so[:-1]
    gid = np.cumsum(is_new) - 1
    n_grp = int(gid[-1]) + 1

    # Accumulate positive and negative counts per (score_group, case_id)
    P_grp = np.zeros((n_grp, n_cases), dtype=np.float64)
    N_grp = np.zeros((n_grp, n_cases), dtype=np.float64)
    pos_m = yo == 1
    neg_m = ~pos_m
    np.add.at(P_grp, (gid[pos_m], co[pos_m]), 1.0)
    np.add.at(N_grp, (gid[neg_m], co[neg_m]), 1.0)

    cum_N = np.cumsum(N_grp, axis=0) - 0.5 * N_grp
    U_mat = P_grp.T @ cum_N
    n_pos_c = P_grp.sum(axis=0)
    n_neg_c = N_grp.sum(axis=0)

    num = ((W @ U_mat) * W).sum(axis=1)
    den = (W @ n_pos_c) * (W @ n_neg_c)
    return num, den


def eval_global_and_same_time(
    y: np.ndarray,
    s: np.ndarray,
    strata: np.ndarray,
    cid: np.ndarray,
    W: np.ndarray,
    exclude_same_video_in_stratum: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Compute Global AUROC, pair-weighted Same-Time AUROC, and G across W (row 0 = point).
    Uses exact N x N case-pair U/D matrices for Same-Time (making even 1000+ exact-second
    strata and diagonal-zeroed cross-video strata 100% exact and ~100x faster).
    """
    g_num, g_den = weighted_auc_vec(y, s, cid, W)
    g_vals = np.divide(g_num, g_den, out=np.full(W.shape[0], np.nan), where=g_den > 0)

    n_cases = W.shape[1]
    U_st = np.zeros((n_cases, n_cases), dtype=np.float64)
    D_st = np.zeros((n_cases, n_cases), dtype=np.float64)

    order_t = np.argsort(strata, kind="mergesort")
    t_s = strata[order_t]
    y_s = y[order_t]
    sc_s = s[order_t]
    c_s = cid[order_t]
    splits = np.r_[0, np.flatnonzero(np.diff(t_s)) + 1, len(t_s)]

    total_strata = len(splits) - 1
    contrib_strata = 0
    covered_frames = 0

    for k in range(total_strata):
        a, b = splits[k], splits[k + 1]
        yt = y_s[a:b]
        n1 = int(yt.sum())
        n0 = (b - a) - n1
        if n1 == 0 or n0 == 0:
            continue
        sct = sc_s[a:b]
        ct = c_s[a:b]
        p_idx = np.flatnonzero(yt == 1)
        n_idx = np.flatnonzero(yt == 0)
        cp = ct[p_idx]
        cn = ct[n_idx]
        sp = sct[p_idx]
        sn = sct[n_idx]
        diff = sp[:, None] - sn[None, :]
        wins = (diff > 0).astype(np.float64) + 0.5 * (diff == 0).astype(np.float64)
        np.add.at(U_st, (cp[:, None], cn[None, :]), wins)
        np.add.at(D_st, (cp[:, None], cn[None, :]), 1.0)
        if exclude_same_video_in_stratum:
            if (cp[:, None] != cn[None, :]).any():
                contrib_strata += 1
                covered_frames += (b - a)
        else:
            contrib_strata += 1
            covered_frames += (b - a)

    if exclude_same_video_in_stratum:
        np.fill_diagonal(U_st, 0.0)
        np.fill_diagonal(D_st, 0.0)

    st_num = ((W @ U_st) * W).sum(axis=1)
    st_den = ((W @ D_st) * W).sum(axis=1)
    st_vals = np.divide(st_num, st_den, out=np.full(W.shape[0], np.nan), where=st_den > 0)
    gap_vals = g_vals - st_vals
    meta = {
        "global_pairs": int(round(g_den[0])),
        "same_time_pairs": int(round(st_den[0])),
        "total_strata": total_strata,
        "contrib_strata": contrib_strata,
        "stratum_frame_coverage": covered_frames / len(y) if len(y) else np.nan,
    }
    return g_vals, st_vals, gap_vals, meta


def ci95(arr: np.ndarray) -> tuple[float, float, float, int]:
    pt = float(arr[0])
    b = arr[1:]
    valid = b[np.isfinite(b)]
    if len(valid) == 0:
        return pt, float("nan"), float("nan"), 0
    lo, hi = np.percentile(valid, [2.5, 97.5])
    return pt, float(lo), float(hi), int(len(valid))


def fit_time_only_prior(train_df: pd.DataFrame, test_df: pd.DataFrame, dtype=np.float64) -> pd.DataFrame:
    """Strictly causal 5-second elapsed-time Laplace (+1) prior over classes 0..10."""
    ct = pd.crosstab(train_df["time_bin5"], train_df["labels"]).reindex(columns=COMMON_CLASSES, fill_value=0)
    probs_by_bin = (ct + 1.0).div((ct + 1.0).sum(axis=1), axis=0)
    marginal = train_df["labels"].value_counts().reindex(COMMON_CLASSES, fill_value=0) + 1.0
    marginal = marginal / marginal.sum()
    t_bins = test_df["time_bin5"].to_numpy()
    out = test_df.copy()
    for c in COMMON_CLASSES:
        cmap = probs_by_bin[c].to_dict()
        out[f"TimeOnly_p{c}"] = np.array([cmap.get(b, float(marginal[c])) for b in t_bins], dtype=dtype)
    return out


def independent_sklearn_mw_check(df: pd.DataFrame, cid: np.ndarray, W: np.ndarray, strata_col: str, cls: int, model: str, check_draws=(0, 1, 17, 317, 1999)):
    """Second completely independent implementation using sklearn roc_auc_score and direct stratified Mann-Whitney."""
    y = (df["labels"].to_numpy() == cls).astype(int)
    s = df[f"{model}_p{cls}"].to_numpy(dtype=np.float64)
    st = df[strata_col].to_numpy()
    g_vec, st_vec, _, _ = eval_global_and_same_time(y, s, st, cid, W)
    diffs = []
    for b in check_draws:
        w_obs = W[b, cid]
        g_sk = float(roc_auc_score(y, s, sample_weight=w_obs))
        # Direct stratified Mann-Whitney pair counting on expanded replicate
        rep_idx = np.repeat(np.arange(len(y)), w_obs.astype(int))
        yr, sr, tr = y[rep_idx], s[rep_idx], st[rep_idx]
        u_sum = 0.0
        d_sum = 0.0
        for tv in np.unique(tr):
            mt = tr == tv
            yt = yr[mt]
            n1 = int(yt.sum())
            n0 = len(yt) - n1
            if n1 == 0 or n0 == 0:
                continue
            st_s = sr[mt]
            u_sum += n1 * n0 * float(roc_auc_score(yt, st_s))
            d_sum += n1 * n0
        st_sk = u_sum / d_sum if d_sum > 0 else float("nan")
        diffs.append({
            "draw_index": int(b),
            "vec_global": float(g_vec[b]),
            "sklearn_global": g_sk,
            "abs_diff_global": abs(float(g_vec[b]) - g_sk),
            "vec_same_time": float(st_vec[b]),
            "sklearn_same_time": st_sk,
            "abs_diff_same_time": abs(float(st_vec[b]) - st_sk),
        })
    return diffs


def main():
    t0 = time.time()
    print("=== STEP 2: CATARACT-1K INDEPENDENT AUDIT ===")
    # 1. Verify official zip & extracted copies
    zip_sha = hashlib.sha256(CAT_ZIP.read_bytes()).hexdigest()
    assert zip_sha == "adf3132f841cbd3dfe4feb0a75cdca26b5680fdf77d680ec7a2c32570b12f86d", f"Zip SHA mismatch: {zip_sha}"

    copy_checks = []
    with zipfile.ZipFile(CAT_ZIP, "r") as topz:
        for fn in ["cataract1k_splits.csv", "ACTION_LABEL_NAMES.txt", "manual_annotations.zip", "model_labels.zip", "README.md", "scripts.zip"]:
            b_zip = topz.read(fn)
            h_zip = sha256_bytes(b_zip)
            raw_p = CAT_RAW / fn
            h_raw = hashlib.sha256(raw_p.read_bytes()).hexdigest() if raw_p.exists() else "MISSING"
            copy_checks.append({"file": fn, "bytes": len(b_zip), "zip_sha256": h_zip, "raw_copy_sha256": h_raw, "match": h_zip == h_raw})
        splits_df = pd.read_csv(io.BytesIO(topz.read("cataract1k_splits.csv")))
        id_to_name, name_to_id = parse_action_names(topz.read("ACTION_LABEL_NAMES.txt").decode("utf-8"))
        manual_zip_bytes = topz.read("manual_annotations.zip")
        model_zip_bytes = topz.read("model_labels.zip")

    assert all(c["match"] for c in copy_checks), f"Extracted copy mismatch: {copy_checks}"
    print("Official zip SHA-256 and all 6 extracted copies verified 100% identical.")

    # 2. Split integrity checks
    assert not splits_df["video_id"].duplicated().any(), "Duplicate video_id in cataract1k_splits.csv!"
    split_counts = splits_df["split"].value_counts().to_dict()
    train_vids = sorted(splits_df.loc[splits_df["split"] == "train", "video_id"].astype(str).tolist())
    val_vids = sorted(splits_df.loc[splits_df["split"] == "val", "video_id"].astype(str).tolist())
    test_vids = sorted(splits_df.loc[splits_df["split"] == "test", "video_id"].astype(str).tolist())
    unk_vids = sorted(splits_df.loc[splits_df["split"] == "unknown", "video_id"].astype(str).tolist())
    assert len(set(train_vids) & set(test_vids)) == 0
    assert len(set(train_vids) & set(val_vids)) == 0
    assert len(set(test_vids) & set(val_vids)) == 0
    print(f"Splits verified (zero overlap): {split_counts}")

    # 3. Load manual_annotations directly from manual_annotations.zip
    manual_by_vid: dict[str, pd.DataFrame] = {}
    with zipfile.ZipFile(io.BytesIO(manual_zip_bytes), "r") as mz:
        for name in mz.namelist():
            if name.endswith(".csv") and "agreement_set" not in name:
                vid = Path(name).stem
                mdf = pd.read_csv(io.BytesIO(mz.read(name)))
                manual_by_vid[vid] = mdf

    missing_manual_train = [v for v in train_vids if v not in manual_by_vid]
    missing_manual_test = [v for v in test_vids if v not in manual_by_vid]
    print(f"Manual annotation CSVs loaded: {len(manual_by_vid)}; missing in train={missing_manual_train}, missing in test={missing_manual_test}")

    # 4. Load ALL model_labels rows directly from model_labels.zip for train (181) and test (91)
    def load_split_from_zip(mz_bytes: bytes, vids: list[str], split_name: str):
        qc_issues = []
        class_counts_raw = {}
        first_frames = []
        frame_diffs = []
        dfs_out = []
        with zipfile.ZipFile(io.BytesIO(mz_bytes), "r") as modz:
            # Discover prefix inside model_labels.zip
            names_set = set(modz.namelist())
            prefix = "model_labels/" if f"model_labels/GLSFormer/{vids[0]}.csv" in names_set else ""
            for vid in vids:
                per_m = {}
                for m in MODELS:
                    key = f"{prefix}{m}/{vid}.csv"
                    if key not in names_set:
                        qc_issues.append({"split": split_name, "video": vid, "model": m, "issue": "MISSING_FILE"})
                        continue
                    d = pd.read_csv(io.BytesIO(modz.read(key)))
                    if d["frame"].duplicated().any():
                        qc_issues.append({"split": split_name, "video": vid, "model": m, "issue": f"DUP_FRAMES:{d['frame'].duplicated().sum()}"})
                    if not d["frame"].is_monotonic_increasing:
                        qc_issues.append({"split": split_name, "video": vid, "model": m, "issue": "UNSORTED_FRAMES"})
                    per_m[m] = d

                base = per_m["GLSFormer"]
                first_frames.append(int(base["frame"].iloc[0]))
                if len(base) > 1:
                    frame_diffs.extend(np.diff(base["frame"].to_numpy()).tolist())

                # Check exact alignment across all 4 models without silent intersection
                for m in MODELS[1:]:
                    dm = per_m[m]
                    if len(dm) != len(base) or not np.array_equal(dm["frame"].to_numpy(), base["frame"].to_numpy()):
                        qc_issues.append({"split": split_name, "video": vid, "model": m, "issue": f"FRAME_MISMATCH:{len(dm)}vs{len(base)}"})
                    if not np.array_equal(dm["labels"].to_numpy(), base["labels"].to_numpy()):
                        qc_issues.append({"split": split_name, "video": vid, "model": m, "issue": "LABEL_MISMATCH"})

                # Count raw labels 0..12 and 99
                vc = base["labels"].value_counts().to_dict()
                for k, v in vc.items():
                    class_counts_raw[int(k)] = class_counts_raw.get(int(k), 0) + int(v)

                # Check prob0..prob12 finiteness and [0,1] bounds
                for m in MODELS:
                    dm = per_m[m]
                    for c in range(13):
                        col = f"prob{c}"
                        vals = dm[col].to_numpy(dtype=np.float64)
                        n_nan = int((~np.isfinite(vals)).sum())
                        if n_nan > 0 and c <= 10:
                            qc_issues.append({"split": split_name, "video": vid, "model": m, "issue": f"NONFINITE_{col}:{n_nan}"})
                        if n_nan == 0 and ((vals < -1e-9).any() or (vals > 1.0 + 1e-9).any()):
                            qc_issues.append({"split": split_name, "video": vid, "model": m, "issue": f"OUT_OF_RANGE_{col}"})

                # Build combined video dataframe (keep all rows in 0..10; record excluded counts)
                mask_0_10 = base["labels"].isin(COMMON_CLASSES).to_numpy()
                sub = base.loc[mask_0_10, ["video", "frame", "labels"]].copy().reset_index(drop=True)
                for m in MODELS:
                    dm = per_m[m].loc[mask_0_10].reset_index(drop=True)
                    for c in COMMON_CLASSES:
                        sub[f"{m}_p{c}"] = dm[f"prob{c}"].to_numpy(dtype=np.float64)
                dfs_out.append(sub)

        full = pd.concat(dfs_out, ignore_index=True)
        return full, qc_issues, class_counts_raw, first_frames, frame_diffs

    train_all, qc_tr, raw_cls_tr, ff_tr, fd_tr = load_split_from_zip(model_zip_bytes, train_vids, "train")
    test_all, qc_te, raw_cls_te, ff_te, fd_te = load_split_from_zip(model_zip_bytes, test_vids, "test")
    assert len(qc_tr) == 0 and len(qc_te) == 0, f"QC issues found: tr={qc_tr[:5]}, te={qc_te[:5]}"

    print(f"Train all QC-passing rows (0..10): {len(train_all)} ({train_all['video'].nunique()} vids); raw class counts={raw_cls_tr}")
    print(f"Test  all QC-passing rows (0..10): {len(test_all)} ({test_all['video'].nunique()} vids); raw class counts={raw_cls_te}")
    print(f"First frame values (train/test): {set(ff_tr)} / {set(ff_te)}; adjacent frame diffs: {pd.Series(fd_tr + fd_te).value_counts().to_dict()}")

    # 5. Empirical Timeline Mapping Verification on ALL 91 test videos (labels in 1..10)
    active_mask = test_all["labels"].isin(ACTIVE_CLASSES).to_numpy()
    test_active = test_all.loc[active_mask, ["video", "frame", "labels"]].copy().reset_index(drop=True)
    n_active_pts = len(test_active)
    print(f"Test active points (labels 1..10): {n_active_pts}")

    mappings = {
        "(frame-1)/30": lambda f: (f - 1.0) / 30.0,
        "(frame-1)/6": lambda f: (f - 1.0) / 6.0,
        "(frame-1)/5": lambda f: (f - 1.0) / 5.0,
    }
    tols = [0.0, 0.5, 1.0, 2.0]

    # Pre-index manual intervals by (video, class_id)
    man_intervals: dict[tuple[str, int], list[tuple[float, float]]] = {}
    man_max_stop: dict[str, float] = {}
    for vid in test_vids:
        mdf = manual_by_vid[vid]
        man_max_stop[vid] = float(mdf["time_stop"].max())
        for _, r in mdf.iterrows():
            act = str(r["activity"]).strip()
            cid_act = name_to_id.get(act, -1)
            man_intervals.setdefault((vid, cid_act), []).append((float(r["time_start"]), float(r["time_stop"])))

    # Compute min distance from mapped time to any matching-class manual interval for each point
    map_dists = {}
    for mname, fn in mappings.items():
        t_mapped = fn(test_active["frame"].to_numpy(dtype=np.float64))
        dists = np.full(n_active_pts, np.inf, dtype=np.float64)
        for idx in range(n_active_pts):
            vid = test_active["video"].iat[idx]
            cls = int(test_active["labels"].iat[idx])
            tval = t_mapped[idx]
            ivs = man_intervals.get((vid, cls), [])
            if ivs:
                best = np.inf
                for ts, te in ivs:
                    if ts <= tval <= te:
                        d = 0.0
                    elif tval < ts:
                        d = ts - tval
                    else:
                        d = tval - te
                    if d < best:
                        best = d
                dists[idx] = best
        map_dists[mname] = dists

    time_summary_rows = []
    for mname in mappings:
        dists = map_dists[mname]
        for tol in tols:
            matched = int((dists <= tol + 1e-12).sum())
            time_summary_rows.append({
                "mapping": mname,
                "tolerance_s": tol,
                "total_active_points": n_active_pts,
                "matched_points": matched,
                "unmatched_points": n_active_pts - matched,
                "match_rate": matched / n_active_pts,
            })
    df_time_sum = pd.DataFrame(time_summary_rows)
    df_time_sum.to_csv(CAT_OUT / "time_mapping_summary.csv", index=False, encoding="utf-8-sig")
    print("\n=== TIMELINE MAPPING DIAGNOSTIC (ALL 91 TEST VIDEOS, ACTIVE LABELS 1..10) ===")
    print(df_time_sum.to_string(index=False))

    # Per-video & per-class diagnostics (at primary delta=1.0 and all tols for (frame-1)/6)
    per_vid_rows = []
    for vid in test_vids:
        vm = (test_active["video"] == vid).to_numpy()
        fmax = float(test_all.loc[test_all["video"] == vid, "frame"].max())
        row = {
            "video_id": vid,
            "active_points": int(vm.sum()),
            "manual_last_stop_s": man_max_stop[vid],
            "last_sample_div30_s": (fmax - 1.0) / 30.0,
            "last_sample_div6_s": (fmax - 1.0) / 6.0,
            "last_sample_div5_s": (fmax - 1.0) / 5.0,
        }
        for mname in mappings:
            tag = mname.replace("(frame-1)/", "div")
            for tol in tols:
                row[f"{tag}_tol{tol}_matched"] = int((map_dists[mname][vm] <= tol + 1e-12).sum())
        per_vid_rows.append(row)
    pd.DataFrame(per_vid_rows).to_csv(CAT_OUT / "time_mapping_per_video.csv", index=False, encoding="utf-8-sig")

    per_cls_rows = []
    for c in ACTIVE_CLASSES:
        cm = (test_active["labels"] == c).to_numpy()
        for mname in mappings:
            for tol in tols:
                matched = int((map_dists[mname][cm] <= tol + 1e-12).sum())
                per_cls_rows.append({
                    "class_id": c,
                    "step_name": id_to_name[c],
                    "mapping": mname,
                    "tolerance_s": tol,
                    "active_points": int(cm.sum()),
                    "matched_points": matched,
                    "unmatched_points": int(cm.sum()) - matched,
                    "match_rate": matched / int(cm.sum()) if cm.sum() else np.nan,
                })
    pd.DataFrame(per_cls_rows).to_csv(CAT_OUT / "time_mapping_per_class.csv", index=False, encoding="utf-8-sig")

    # Independently identify unmatched active points at delta=1.0 under (frame-1)/6
    d_div6 = map_dists["(frame-1)/6"]
    unmatched_idx = np.flatnonzero(d_div6 > 1.0 + 1e-12)
    outlier_rows = []
    for idx in unmatched_idx:
        vid = test_active["video"].iat[idx]
        fr = int(test_active["frame"].iat[idx])
        cls = int(test_active["labels"].iat[idx])
        sec = (fr - 1.0) / 6.0
        mdf = manual_by_vid[vid]
        overlapping = mdf[(mdf["time_start"] <= sec + 1.0) & (mdf["time_stop"] >= sec - 1.0)]
        man_acts = "; ".join(
            f"{r['activity']}[{r['time_start']:.2f},{r['time_stop']:.2f}]"
            for _, r in overlapping.iterrows()
        )
        outlier_rows.append({
            "video_id": vid,
            "frame": fr,
            "sec_div6": sec,
            "model_csv_label_id": cls,
            "model_csv_label_name": id_to_name[cls],
            "min_dist_to_same_class_manual_s": float(d_div6[idx]) if np.isfinite(d_div6[idx]) else "NO_SAME_CLASS_INTERVAL",
            "manual_annotations_overlapping_pm1s": man_acts if man_acts else "NONE",
            "note": "LOCAL_ONLY_AUDIT_RECORD_DO_NOT_ADJUDICATE_TRUTH",
        })
    df_outliers = pd.DataFrame(outlier_rows)
    df_outliers.to_csv(CAT_OUT / "local_only_outlier_points.csv", index=False, encoding="utf-8-sig")
    outlier_keys = set(zip(df_outliers["video_id"], df_outliers["frame"])) if len(df_outliers) else set()
    outlier_vids = sorted(df_outliers["video_id"].unique().tolist()) if len(df_outliers) else []
    print(f"\nIndependently discovered outlier active points (div6, tol=1.0s): {len(df_outliers)} points in {len(outlier_vids)} videos ({outlier_vids})")
    if len(df_outliers):
        print(df_outliers[["video_id", "frame", "sec_div6", "model_csv_label_id", "model_csv_label_name", "manual_annotations_overlapping_pm1s"]].to_string(index=False))

    # Confirm whether (frame-1)/6 is empirically supported (>99.9% match at tol=1.0s vs <50% for alternatives)
    div6_match_rate = float((d_div6 <= 1.0 + 1e-12).mean())
    div6_supported = div6_match_rate > 0.999
    assert div6_supported, f"Unexpectedly low (frame-1)/6 match rate: {div6_match_rate}"

    # 6. Construct Tracks A, B, C, D, E, F, G1, G2
    def prep_track_df(df: pd.DataFrame, div: float, subset_mod30: bool, float32_probs: bool) -> pd.DataFrame:
        d = df[df["frame"] % 30 == 1].copy().reset_index(drop=True) if subset_mod30 else df.copy().reset_index(drop=True)
        d["sec"] = (d["frame"] - 1.0) / div
        d["sec_int"] = np.rint(d["sec"]).astype(int)
        d["time_bin5"] = (np.floor(d["sec"] / 5.0) * 5).astype(int)
        if float32_probs:
            for m in MODELS:
                for c in COMMON_CLASSES:
                    d[f"{m}_p{c}"] = d[f"{m}_p{c}"].astype(np.float32).astype(np.float64)
        return d

    # Track A (exact original: frame % 30 == 1, /30, float32)
    tr_A = prep_track_df(train_all, 30.0, True, True)
    te_A = fit_time_only_prior(tr_A, prep_track_df(test_all, 30.0, True, True), dtype=np.float32)
    for c in COMMON_CLASSES:
        te_A[f"TimeOnly_p{c}"] = te_A[f"TimeOnly_p{c}"].astype(np.float64)

    # Track B (same rows as A, /6, float64)
    tr_B = prep_track_df(train_all, 6.0, True, False)
    te_B = fit_time_only_prior(tr_B, prep_track_df(test_all, 6.0, True, False), dtype=np.float64)

    # Track C (all QC rows, /6, float64)
    tr_C = prep_track_df(train_all, 6.0, False, False)
    te_C = fit_time_only_prior(tr_C, prep_track_df(test_all, 6.0, False, False), dtype=np.float64)

    # Track D (C minus outlier active points; shares C train prior!)
    mask_keep_D = np.array([(v, int(f)) not in outlier_keys for v, f in zip(te_C["video"], te_C["frame"])], dtype=bool)
    te_D = te_C.loc[mask_keep_D].copy().reset_index(drop=True)

    # Track E (C minus outlier videos; shares C train prior!)
    te_E = te_C.loc[~te_C["video"].isin(outlier_vids)].copy().reset_index(drop=True)

    # Track F (C test set, train excluding missing_manual_train videos)
    tr_F = tr_C.loc[~tr_C["video"].isin(missing_manual_train)].copy().reset_index(drop=True)
    te_F = fit_time_only_prior(tr_F, prep_track_df(test_all, 6.0, False, False), dtype=np.float64)

    # Data flow table
    flow_rows = [
        {"stage": "Official splits total", "train_videos": len(train_vids), "val_videos": len(val_vids), "test_videos": len(test_vids), "unknown_videos": len(unk_vids), "train_rows": len(tr_C), "test_rows": len(te_C), "note": "Zero overlap across splits; val/unknown unused"},
        {"stage": "Track A (Original repro: mod30, /30, f32)", "train_videos": tr_A["video"].nunique(), "val_videos": 0, "test_videos": te_A["video"].nunique(), "unknown_videos": 0, "train_rows": len(tr_A), "test_rows": len(te_A), "note": "Reproduces original run_cataract1k_cross_procedure_audit.py"},
        {"stage": "Track B (Time fix only: mod30, /6, f64)", "train_videos": tr_B["video"].nunique(), "val_videos": 0, "test_videos": te_B["video"].nunique(), "unknown_videos": 0, "train_rows": len(tr_B), "test_rows": len(te_B), "note": "Identical rows to A; tests time-unit change alone"},
        {"stage": "Track C (Revised primary: all 1Hz, /6, f64)", "train_videos": tr_C["video"].nunique(), "val_videos": 0, "test_videos": te_C["video"].nunique(), "unknown_videos": 0, "train_rows": len(tr_C), "test_rows": len(te_C), "note": f"Supported by {int((d_div6<=1.0).sum())}/{n_active_pts} ({div6_match_rate*100:.3f}%) manual match"},
        {"stage": "Track D (Parallel: C minus outlier points)", "train_videos": tr_C["video"].nunique(), "val_videos": 0, "test_videos": te_D["video"].nunique(), "unknown_videos": 0, "train_rows": len(tr_C), "test_rows": len(te_D), "note": f"Removed {len(te_C)-len(te_D)} unmatched active points; shared C prior"},
        {"stage": "Track E (Parallel: C minus outlier videos)", "train_videos": tr_C["video"].nunique(), "val_videos": 0, "test_videos": te_E["video"].nunique(), "unknown_videos": 0, "train_rows": len(tr_C), "test_rows": len(te_E), "note": f"Removed {te_C['video'].nunique()-te_E['video'].nunique()} outlier videos ({len(te_C)-len(te_E)} rows); NOT stacked on D"},
        {"stage": "Track F (Train sensitivity: drop 3 no-manual train vids)", "train_videos": tr_F["video"].nunique(), "val_videos": 0, "test_videos": te_F["video"].nunique(), "unknown_videos": 0, "train_rows": len(tr_F), "test_rows": len(te_F), "note": f"Dropped train vids {missing_manual_train} from Time-Only prior only"},
        {"stage": "Track G1 (Exact-second strata on C)", "train_videos": tr_C["video"].nunique(), "val_videos": 0, "test_videos": te_C["video"].nunique(), "unknown_videos": 0, "train_rows": len(tr_C), "test_rows": len(te_C), "note": "Same C rows/prior; Same-Time uses exact integer second"},
        {"stage": "Track G2 (Cross-video-only 5s strata on C)", "train_videos": tr_C["video"].nunique(), "val_videos": 0, "test_videos": te_C["video"].nunique(), "unknown_videos": 0, "train_rows": len(tr_C), "test_rows": len(te_C), "note": "Same C rows/prior/Global pairs; excludes same-video pairs inside 5s strata"},
    ]
    pd.DataFrame(flow_rows).to_csv(CAT_OUT / "data_flow.csv", index=False, encoding="utf-8-sig")

    # Shared 91-video bootstrap weight matrix W_91 and 89-video standalone matrix W_89
    vids_91 = sorted(te_C["video"].unique().tolist())
    assert vids_91 == test_vids and len(vids_91) == 91
    W_91 = make_weights(len(vids_91), B, SEED)

    vids_E = sorted(te_E["video"].unique().tolist())
    W_E_standalone = make_weights(len(vids_E), B, SEED)

    # Also build paired W_E_from_91 (zeroing out outlier videos in W_91 for paired E - C contrast!)
    keep_idx_91 = [i for i, v in enumerate(vids_91) if v not in set(outlier_vids)]
    W_E_paired91 = W_91[:, keep_idx_91].copy()

    tracks_spec = [
        ("A", te_A, vids_91, W_91, "time_bin5", False),
        ("B", te_B, vids_91, W_91, "time_bin5", False),
        ("C", te_C, vids_91, W_91, "time_bin5", False),
        ("D", te_D, vids_91, W_91, "time_bin5", False),
        ("E", te_E, vids_E, W_E_standalone, "time_bin5", False),
        ("F", te_F, vids_91, W_91, "time_bin5", False),
        ("G1_exact_sec", te_C, vids_91, W_91, "sec_int", False),
        ("G2_cross_vid_5s", te_C, vids_91, W_91, "time_bin5", True),
    ]

    macro_rows = []
    step_rows = []
    support_rows = []
    rank_rows = []
    store_macro_draws = {}  # track -> model -> (g_mat, st_mat, gap_mat)
    store_step_draws = {}   # (track, cls, model) -> (gv, stv, gapv)

    def run_track(tname, df, vid_list, W_mat, strata_col, excl_same_vid, record_tables=True):
        vid_map = {v: i for i, v in enumerate(vid_list)}
        cid = df["video"].map(vid_map).to_numpy(dtype=int)
        strata = df[strata_col].to_numpy()
        macro_g = {m: [] for m in ALL_MODELS}
        macro_st = {m: [] for m in ALL_MODELS}
        macro_gap = {m: [] for m in ALL_MODELS}

        for c in COMMON_CLASSES:
            y = (df["labels"].to_numpy() == c).astype(np.int32)
            n_pos = int(y.sum())
            n_pos_cases = int(df.loc[y == 1, "video"].nunique())
            for m in ALL_MODELS:
                s = df[f"{m}_p{c}"].to_numpy(dtype=np.float64)
                gv, stv, gapv, meta = eval_global_and_same_time(y, s, strata, cid, W_mat, exclude_same_video_in_stratum=excl_same_vid)
                if record_tables:
                    store_step_draws[(tname, c, m)] = (gv, stv, gapv)
                    if m == "GLSFormer":
                        support_rows.append({
                            "track": tname, "class_id": c, "step_name": id_to_name[c],
                            "cases": len(vid_list), "pos_cases": n_pos_cases,
                            "frames": len(y), "pos_frames": n_pos,
                            "global_pairs": meta["global_pairs"], "same_time_pairs": meta["same_time_pairs"],
                            "total_strata": meta["total_strata"], "contrib_strata": meta["contrib_strata"],
                            "stratum_frame_coverage": meta["stratum_frame_coverage"],
                        })
                    gp, glo, ghi, gvb = ci95(gv)
                    sp_, slo, shi, svb = ci95(stv)
                    dp, dlo, dhi, dvb = ci95(gapv)
                    step_rows.append({
                        "track": tname, "class_id": c, "step_name": id_to_name[c], "model": m,
                        "cases": len(vid_list), "pos_cases": n_pos_cases, "frames": len(y), "pos_frames": n_pos,
                        "global_auroc": gp, "global_lo": glo, "global_hi": ghi, "global_valid_B": gvb,
                        "same_time_auroc": sp_, "same_time_lo": slo, "same_time_hi": shi, "same_time_valid_B": svb,
                        "gap_G": dp, "gap_lo": dlo, "gap_hi": dhi, "gap_valid_B": dvb,
                    })
                if c in ACTIVE_CLASSES:
                    macro_g[m].append(gv)
                    macro_st[m].append(stv)
                    macro_gap[m].append(gapv)

        res_m = {}
        for m in ALL_MODELS:
            # Strict 10-class mean (no silent nanmean! If any of 10 classes is NaN in draw b, draw b is NaN)
            g_stack = np.vstack(macro_g[m])
            st_stack = np.vstack(macro_st[m])
            g_mean = np.mean(g_stack, axis=0)
            st_mean = np.mean(st_stack, axis=0)
            gap_mean = g_mean - st_mean
            res_m[m] = (g_mean, st_mean, gap_mean)
            if record_tables:
                gp, glo, ghi, gvb = ci95(g_mean)
                sp_, slo, shi, svb = ci95(st_mean)
                dp, dlo, dhi, dvb = ci95(gap_mean)
                macro_rows.append({
                    "track": tname, "model": m, "cases": len(vid_list), "frames": len(df),
                    "n_active_steps": 10,
                    "macro_global_auroc": gp, "macro_global_lo": glo, "macro_global_hi": ghi, "macro_global_valid_B_all10": gvb,
                    "macro_same_time_auroc": sp_, "macro_same_time_lo": slo, "macro_same_time_hi": shi, "macro_same_time_valid_B_all10": svb,
                    "macro_gap_G": dp, "macro_gap_lo": dlo, "macro_gap_hi": dhi, "macro_gap_valid_B_all10": dvb,
                })
        return res_m

    for tname, df, vid_list, W_mat, strata_col, excl_same_vid in tracks_spec:
        print(f"Running track {tname} (cases={len(vid_list)}, frames={len(df)}, strata={strata_col}, cross_vid_only={excl_same_vid})...")
        store_macro_draws[tname] = run_track(tname, df, vid_list, W_mat, strata_col, excl_same_vid, record_tables=True)

    # Paired E evaluated on W_E_paired91 (same 91-case bootstrap draws as C, dropping outlier videos inside each draw!)
    print("Running paired E_on_W91 for exact paired E - C contrast...")
    E_paired91_macro = run_track("E_paired91", te_E, vids_E, W_E_paired91, "time_bin5", False, record_tables=False)

    # Verify Track F visual models are 100% identical to Track C
    for m in MODELS:
        assert np.allclose(store_macro_draws["F"][m][0], store_macro_draws["C"][m][0], atol=0, rtol=0)
        assert np.allclose(store_macro_draws["F"][m][1], store_macro_draws["C"][m][1], atol=0, rtol=0)
    print("Verified Track F visual models are bit-for-bit identical to Track C.")

    # Paired sensitivity contrasts: D - C, E - C (using W_E_paired91!), F - C, G1 - C, G2 - C
    contrast_rows = []
    for cname, m_dict in [
        ("D_minus_C", store_macro_draws["D"]),
        ("E_minus_C_paired91", E_paired91_macro),
        ("F_minus_C", store_macro_draws["F"]),
        ("G1_exact_sec_minus_C", store_macro_draws["G1_exact_sec"]),
        ("G2_cross_vid_5s_minus_C", store_macro_draws["G2_cross_vid_5s"]),
    ]:
        for m in ALL_MODELS:
            dg = m_dict[m][0] - store_macro_draws["C"][m][0]
            ds = m_dict[m][1] - store_macro_draws["C"][m][1]
            dgap = m_dict[m][2] - store_macro_draws["C"][m][2]
            gp, glo, ghi, gvb = ci95(dg)
            sp_, slo, shi, svb = ci95(ds)
            dp, dlo, dhi, dvb = ci95(dgap)
            contrast_rows.append({
                "contrast": cname, "model": m,
                "delta_macro_global": gp, "delta_macro_global_lo": glo, "delta_macro_global_hi": ghi, "abs_delta_global": abs(gp), "valid_B": gvb,
                "delta_macro_same_time": sp_, "delta_macro_same_time_lo": slo, "delta_macro_same_time_hi": shi, "abs_delta_same_time": abs(sp_),
                "delta_macro_gap_G": dp, "delta_macro_gap_lo": dlo, "delta_macro_gap_hi": dhi, "abs_delta_gap_G": abs(dp),
            })

    # Step-level rank comparisons & fixed pair contrasts across all tracks
    df_step = pd.DataFrame(step_rows)
    for tname, _, _, _, _, _ in tracks_spec:
        for c in ACTIVE_CLASSES:
            sub = df_step[(df_step["track"] == tname) & (df_step["class_id"] == c) & (df_step["model"].isin(MODELS))]
            rg = sub.sort_values("global_auroc", ascending=False)["model"].tolist()
            rs = sub.sort_values("same_time_auroc", ascending=False)["model"].tolist()
            rank_rows.append({
                "track": tname, "class_id": c, "step_name": id_to_name[c],
                "global_rank": " > ".join(rg), "same_time_rank": " > ".join(rs),
                "top1_changed": rg[0] != rs[0], "any_rank_changed": rg != rs,
            })

    # Fixed focal pair contrasts (Class 3 GLSFormer - MAEfull; Class 9 JEPA - MAEattn) across all tracks
    focal_rows = []
    focal_pairs = [(3, "Capsulorhexis", "GLSFormer", "MAEfull"), (9, "Wound closure/hydration", "JEPA", "MAEattn")]
    for tname, _, _, _, _, _ in tracks_spec:
        for cls, sname, left_m, right_m in focal_pairs:
            lg, lst, _ = store_step_draws[(tname, cls, left_m)]
            rg, rst, _ = store_step_draws[(tname, cls, right_m)]
            dg = lg - rg
            dst = lst - rst
            dd = dg - dst
            gp, glo, ghi, gvb = ci95(dg)
            sp_, slo, shi, svb = ci95(dst)
            dp, dlo, dhi, dvb = ci95(dd)
            valid = np.isfinite(dg[1:]) & np.isfinite(dst[1:])
            rev_pos_to_neg = float(((dg[1:][valid] > 0) & (dst[1:][valid] < 0)).mean())
            rev_any_sign = float(((dg[1:][valid] * dst[1:][valid]) < 0).mean())
            focal_rows.append({
                "track": tname, "class_id": cls, "step_name": sname,
                "contrast": f"{left_m}_minus_{right_m}",
                "delta_global": gp, "delta_global_lo": glo, "delta_global_hi": ghi,
                "delta_same_time": sp_, "delta_same_time_lo": slo, "delta_same_time_hi": shi,
                "delta_of_deltas": dp, "delta_of_deltas_lo": dlo, "delta_of_deltas_hi": dhi,
                "boot_prop_left_gt_right_global_AND_lt_same_time": rev_pos_to_neg,
                "boot_prop_any_sign_reversal": rev_any_sign,
                "valid_B": int(valid.sum()),
                "note": "Bootstrap reversal proportion is NOT a p-value; exploratory multiple comparisons",
            })

    # Independent second implementation check (sklearn + direct stratified Mann-Whitney)
    cid_C = te_C["video"].map({v: i for i, v in enumerate(vids_91)}).to_numpy(dtype=int)
    verif = {
        "track_C_class3_GLSFormer": independent_sklearn_mw_check(te_C, cid_C, W_91, "time_bin5", 3, "GLSFormer"),
        "track_C_class9_JEPA": independent_sklearn_mw_check(te_C, cid_C, W_91, "time_bin5", 9, "JEPA"),
        "track_C_class1_MAEattn": independent_sklearn_mw_check(te_C, cid_C, W_91, "time_bin5", 1, "MAEattn"),
        "track_C_class2_TimeOnly": independent_sklearn_mw_check(te_C, cid_C, W_91, "time_bin5", 2, "TimeOnly"),
    }
    max_err = max(
        max(r["abs_diff_global"], r["abs_diff_same_time"])
        for lst in verif.values() for r in lst
    )
    assert max_err < 1e-11, f"Independent implementation mismatch: {max_err}"
    verif["max_abs_diff_overall"] = max_err
    verif["status"] = "PASS_EXACT_TO_1E-11"
    (CAT_OUT / "independent_impl_verification.json").write_text(json.dumps(verif, indent=2) + "\n", encoding="utf-8")

    # Save all CSVs
    df_macro = pd.DataFrame(macro_rows)
    df_macro.to_csv(CAT_OUT / "cataract_macro10_tracks_A_to_G.csv", index=False, encoding="utf-8-sig")
    df_step.to_csv(CAT_OUT / "cataract_per_step_tracks_A_to_G.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(support_rows).to_csv(CAT_OUT / "track_step_support.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(contrast_rows).to_csv(CAT_OUT / "cataract_paired_sensitivity.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(rank_rows).to_csv(CAT_OUT / "cataract_rank_all_steps_all_tracks.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(focal_rows).to_csv(CAT_OUT / "cataract_rank_flips_all_tracks.csv", index=False, encoding="utf-8-sig")

    # Save Table_E5_rechecked.csv (Track C primary + Track A original reference side-by-side)
    e5_rows = []
    for t_label, t_code in [("Revised_Primary_Track_C_1Hz_div6", "C"), ("Original_Repro_Track_A_mod30_div30", "A")]:
        sub_m = df_macro[df_macro["track"] == t_code]
        sub_s = df_step[(df_step["track"] == t_code) & (df_step["class_id"].isin(ACTIVE_CLASSES))]
        for m in ALL_MODELS:
            rm = sub_m[sub_m["model"] == m].iloc[0]
            ms = sub_s[sub_s["model"] == m].sort_values("gap_G", ascending=False).iloc[0]
            e5_rows.append({
                "track_label": t_label, "track": t_code, "model": m,
                "cases": int(rm["cases"]), "frames": int(rm["frames"]),
                "macro_global_auroc": rm["macro_global_auroc"], "macro_global_lo": rm["macro_global_lo"], "macro_global_hi": rm["macro_global_hi"],
                "macro_same_time_auroc": rm["macro_same_time_auroc"], "macro_same_time_lo": rm["macro_same_time_lo"], "macro_same_time_hi": rm["macro_same_time_hi"],
                "macro_gap_G": rm["macro_gap_G"], "macro_gap_lo": rm["macro_gap_lo"], "macro_gap_hi": rm["macro_gap_hi"],
                "max_single_step_G": ms["gap_G"], "max_single_step_name": ms["step_name"],
                "valid_B_all10": int(rm["macro_gap_valid_B_all10"]),
            })
    pd.DataFrame(e5_rows).to_csv(CAT_OUT / "Table_E5_rechecked.csv", index=False, encoding="utf-8-sig")

    print(f"\n=== MACRO-10 SUMMARY (TRACKS A, B, C, D, E, F, G1, G2) — elapsed {time.time()-t0:.1f}s ===")
    print(df_macro[["track", "model", "cases", "frames", "macro_global_auroc", "macro_same_time_auroc", "macro_gap_G", "macro_gap_lo", "macro_gap_hi"]].round(4).to_string(index=False))
    print("\n=== PAIRED SENSITIVITY CONTRASTS (vs C) ===")
    print(pd.DataFrame(contrast_rows)[["contrast", "model", "delta_macro_global", "delta_macro_same_time", "delta_macro_gap_G", "delta_macro_gap_lo", "delta_macro_gap_hi"]].round(5).to_string(index=False))
    print("\n=== FOCAL RANK-FLIP CONTRASTS ===")
    print(pd.DataFrame(focal_rows)[["track", "class_id", "contrast", "delta_global", "delta_same_time", "delta_of_deltas", "boot_prop_left_gt_right_global_AND_lt_same_time"]].round(4).to_string(index=False))
    print(f"\nIndependent sklearn+MW max abs diff: {max_err:.3e}")


if __name__ == "__main__":
    main()
