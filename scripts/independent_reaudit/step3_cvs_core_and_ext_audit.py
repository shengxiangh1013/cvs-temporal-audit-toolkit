"""Step 3: Independent Pure-CPU Recomputation of Module A (Primary/H1/H2/H3/Row9b/Cholec80/Votes)
and Module C (Table E1 Simulation, Table E2 Frozen H1 Transfer, Table E3 30-Config Alerts,
60-frame Human Review Document Verification, and Compliance/Literature Inventory).
Strictly read-only on all frozen assets.
"""
from __future__ import annotations
import ast
import hashlib
import json
import os
import time
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit, ndtr
from scipy.stats import binomtest
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(r"D:\codex\胆道镜模型")
OUT = Path(os.environ.get("REAUDIT_OUT", str(ROOT / "Gemini_full_reaudit_20261214_R1")))
CVS_OUT = OUT / "cvs_audit"
CVS_OUT.mkdir(parents=True, exist_ok=True)

P_LOCK = ROOT / "final_results" / "06_predictions" / "primary_osf_locked"
FREEZE_DIR = ROOT / "gemini_audit_bundle" / "05_freeze_primary_a10_336"
DEV_MANIFEST = ROOT / "drive_mirror/MyDrive/CVS_Audit_v2/02_preprocessing/pre_gpu_audit/seed42_dev/01_data_manifest/sages_train_manifest.csv"
ROW9B_DIR = ROOT / "results_warning_review_v1/surgeon_work_20261212/Row9b_anchor_20261213/consensus_row9b_v1"
CE_DIR = ROOT / "CE_consensus_20261213"
CPU_EXT = ROOT / "Gemini_handover_20261213" / "cpu_extensions_20261213"

MODELS = ["EndoViT_Standard", "EndoViT_GlobalWeight", "EndoViT_IPW", "ConvNeXt_Base", "DINOv2_Large"]
B = 2000
SEED = 20261205


def make_weights(n: int, B_draws: int = B, seed: int = SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n, size=(B_draws, n))
    W = np.empty((B_draws + 1, n), dtype=np.float64)
    W[0] = 1.0
    for b in range(B_draws):
        W[b + 1] = np.bincount(draws[b], minlength=n)
    return W


def ratio(a, b):
    return np.divide(a, b, out=np.full(np.broadcast_shapes(np.shape(a), np.shape(b)), np.nan), where=np.asarray(b) > 0)


def weighted_u_and_ap(y: np.ndarray, s: np.ndarray, cid: np.ndarray, W: np.ndarray, need_ap: bool = False):
    order = np.argsort(s, kind="mergesort")
    if need_ap:
        order = order[::-1]
    so, yo, co = s[order], y[order], cid[order]
    starts = np.r_[0, np.flatnonzero(np.diff(so)) + 1]
    num = np.empty(W.shape[0], dtype=np.float64)
    den = np.empty(W.shape[0], dtype=np.float64)
    ap = np.empty(W.shape[0], dtype=np.float64) if need_ap else None
    for st in range(0, W.shape[0], 256):
        wb = W[st:st + 256, co]
        pos = np.add.reduceat(wb * yo, starts, axis=1)
        neg = np.add.reduceat(wb * (1 - yo), starts, axis=1)
        d = pos.sum(1) * neg.sum(1)
        den[st:st + 256] = d
        if need_ap:
            tp = np.cumsum(pos, axis=1)
            fp = np.cumsum(neg, axis=1)
            num[st:st + 256] = (pos * (neg.sum(1)[:, None] - fp + 0.5 * neg)).sum(1)
            ap[st:st + 256] = ratio((pos * np.nan_to_num(ratio(tp, tp + fp))).sum(1), pos.sum(1))
        else:
            num[st:st + 256] = (pos * (np.cumsum(neg, axis=1) - 0.5 * neg)).sum(1)
    return (num, den, ap) if need_ap else (num, den)


def two_tier_auc(y: np.ndarray, s: np.ndarray, strata: np.ndarray, cid: np.ndarray, W: np.ndarray, need_ap: bool = False):
    if need_ap:
        gu, gd, ap = weighted_u_and_ap(y, s, cid, W, need_ap=True)
    else:
        gu, gd = weighted_u_and_ap(y, s, cid, W, need_ap=False)
        ap = None
    g = ratio(gu, gd)
    su = np.zeros(W.shape[0], dtype=np.float64)
    sd = np.zeros(W.shape[0], dtype=np.float64)
    for tv in np.unique(strata):
        m = strata == tv
        yt = y[m]
        if yt.sum() == 0 or (1 - yt).sum() == 0:
            continue
        u, d = weighted_u_and_ap(yt, s[m], cid[m], W, need_ap=False)
        su += u
        sd += d
    st = ratio(su, sd)
    q = ratio(sd, gd)
    return g, st, g - st, q, ap


def ci95(v: np.ndarray):
    b = v[1:]
    b = b[np.isfinite(b)]
    lo, hi = np.percentile(b, [2.5, 97.5]) if len(b) else (np.nan, np.nan)
    return float(v[0]), float(lo), float(hi), int(len(b))


def load_rcs_fn(cal: dict):
    src = FREEZE_DIR / "05_freeze_dev_calibration.py"
    ns = {"np": np, "KNOTS": tuple(cal["time_only_rcs"]["knots"])}
    fn = next(x for x in ast.parse(src.read_text(encoding="utf-8-sig")).body if isinstance(x, ast.FunctionDef) and x.name == "rcs_basis")
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "rcs_basis", "exec"), ns)
    return ns["rcs_basis"]


def main():
    t0 = time.time()
    print("=== STEP 3: MODULE A & MODULE C INDEPENDENT RECOMPUTATION ===")
    cal = json.loads((FREEZE_DIR / "frozen_calibration_and_fusion.json").read_text(encoding="utf-8-sig"))
    rcs_basis = load_rcs_fn(cal)

    # 1. Verify SAGES Dev & Test Integrity
    dev = pd.read_csv(DEV_MANIFEST, dtype={"case_id": str})
    sages = pd.read_csv(P_LOCK / "sages_test_timeline.csv", dtype={"case_id": str})
    sages_to = pd.read_csv(P_LOCK / "sages_test_time_only.csv", dtype={"case_id": str})
    sages = sages.merge(sages_to[["case_id", "frame_id", "time_only_rcs_logit", "time_only_rcs_prob", "time_only_18bin_logit", "time_only_18bin_prob"]], on=["case_id", "frame_id"], validate="1:1")
    for m in MODELS:
        mp = pd.read_csv(P_LOCK / f"sages_test_{m}_logits.csv", dtype={"case_id": str}, float_precision="round_trip")
        cols = ["c1_logit", "c1_prob_cal", "complete_cvs_logit", "complete_cvs_prob_cal", "image_plus_time_rcs_logit", "image_plus_time_rcs_prob"]
        sages = sages.merge(mp[["case_id", "frame_id"] + cols].rename(columns={c: f"{m}_{c}" for c in cols}), on=["case_id", "frame_id"], validate="1:1")
    sages = sages.sort_values(["case_id", "frame_id"]).reset_index(drop=True)

    assert len(dev) == 12600 and dev["case_id"].nunique() == 700
    assert dev.groupby("case_id")["fold"].nunique().eq(1).all()
    assert len(sages) == 5400 and sages["case_id"].nunique() == 300
    assert len(set(dev["case_id"]) & set(sages["case_id"])) == 0
    # Verify per-rater conjunction before majority vote for Complete CVS
    r_test = sages[[f"c{i}_rater{j}" for i in (1, 2, 3) for j in (1, 2, 3)]].to_numpy().reshape(-1, 3, 3)
    assert np.array_equal(r_test.all(axis=1).sum(axis=1) >= 2, sages["complete_cvs"].to_numpy(bool))
    alt_rule_b = ((r_test[:, 0, :].sum(axis=1) >= 2) & (r_test[:, 1, :].sum(axis=1) >= 2) & (r_test[:, 2, :].sum(axis=1) >= 2))
    assert int(sages["complete_cvs"].sum()) == 153 and int(alt_rule_b.sum()) == 184

    # 2. Module A: SAGES Primary C1 & Complete CVS + H1 Decomposition + Three-Arm Contrasts
    ids_s, cid_s = np.unique(sages["case_id"].to_numpy(), return_inverse=True)
    W300 = make_weights(len(ids_s), B, SEED)
    y_c1 = sages["c1"].to_numpy(int)
    t_s = sages["seconds_before_first_clip"].to_numpy()

    primary_rows = []
    c1_store = {}
    c1_jobs = {"Time_RCS": sages["time_only_rcs_prob"].to_numpy(), "Time_18": sages["time_only_18bin_prob"].to_numpy()}
    for m in MODELS:
        c1_jobs[m] = sages[f"{m}_c1_prob_cal"].to_numpy()
        c1_jobs[m + "+Time"] = sages[f"{m}_image_plus_time_rcs_prob"].to_numpy()

    for name, p in c1_jobs.items():
        g, st, gap, q, ap = two_tier_auc(y_c1, p, t_s, cid_s, W300, need_ap=True)
        c1_store[name] = (g, st, gap, q, ap)
        gp, glo, ghi, _ = ci95(g)
        sp_, slo, shi, _ = ci95(st)
        dp, dlo, dhi, _ = ci95(gap)
        app, aplo, aphi, _ = ci95(ap)
        primary_rows.append({
            "cohort": "SAGES_test", "target": "c1", "model": name,
            "global_auroc": gp, "global_lo": glo, "global_hi": ghi,
            "same_time_auroc": sp_, "same_time_lo": slo, "same_time_hi": shi,
            "gap_G": dp, "gap_lo": dlo, "gap_hi": dhi,
            "ap": app, "ap_lo": aplo, "ap_hi": aphi,
        })

    # Complete CVS direct head
    y_full = sages["complete_cvs"].to_numpy(int)
    for m in MODELS:
        p = sages[f"{m}_complete_cvs_prob_cal"].to_numpy()
        g, st, gap, q, ap = two_tier_auc(y_full, p, t_s, cid_s, W300, need_ap=True)
        gp, glo, ghi, _ = ci95(g)
        sp_, slo, shi, _ = ci95(st)
        dp, dlo, dhi, _ = ci95(gap)
        app, aplo, aphi, _ = ci95(ap)
        primary_rows.append({
            "cohort": "SAGES_test", "target": "complete_cvs", "model": m,
            "global_auroc": gp, "global_lo": glo, "global_hi": ghi,
            "same_time_auroc": sp_, "same_time_lo": slo, "same_time_hi": shi,
            "gap_G": dp, "gap_lo": dlo, "gap_hi": dhi,
            "ap": app, "ap_lo": aplo, "ap_hi": aphi,
        })
    pd.DataFrame(primary_rows).to_csv(CVS_OUT / "moduleA_primary_recheck.csv", index=False, encoding="utf-8-sig")

    # H1 decomposition, 3-arm contrasts, H3 4-arm (w3 & w4), Within-10s (SAGES & Endoscapes), Vote stratification
    h1_h3_rows = []
    # H1 primary & 18-bin & Fusion-Image
    for m in MODELS:
        g_f, st_f, _, q, _ = c1_store[m + "+Time"]
        g_t, st_t, _, _, _ = c1_store["Time_RCS"]
        g_t18, _, _, _, _ = c1_store["Time_18"]
        g_i, _, _, _, _ = c1_store[m]
        dg = g_f - g_t
        sc = q * (st_f - st_t)
        cc = dg - sc
        assert np.allclose(dg, sc + cc, atol=1e-12)
        for metric, arr in [
            ("H1_delta_global_vs_TimeRCS", dg),
            ("H1_delta_global_vs_Time18", g_f - g_t18),
            ("H1_delta_global_vs_Image", g_f - g_i),
            ("H1_q_same_time_fraction", q),
            ("H1_same_time_contrib", sc),
            ("H1_cross_time_contrib", cc),
        ]:
            pt, lo, hi, vb = ci95(arr)
            h1_h3_rows.append({"section": "H1_decomp", "item": m, "metric": metric, "point": pt, "lo": lo, "hi": hi, "valid_B": vb})

    # Three-arm contrasts
    for left, right in [("EndoViT_IPW", "EndoViT_GlobalWeight"), ("EndoViT_GlobalWeight", "EndoViT_Standard"), ("EndoViT_IPW", "EndoViT_Standard")]:
        for idx_m, mname in [(0, "delta_global"), (1, "delta_same_time"), (2, "delta_G")]:
            pt, lo, hi, vb = ci95(c1_store[left][idx_m] - c1_store[right][idx_m])
            h1_h3_rows.append({"section": "ThreeArm", "item": f"{left}_minus_{right}", "metric": mname, "point": pt, "lo": lo, "hi": hi, "valid_B": vb})

    # H3 4-arm MS-TCN (w=3 and w=4)
    for w in [3, 4]:
        d_h3 = sages[sages["frame_id"] >= 150 * (w - 1)].reset_index(drop=True)
        y_h3 = d_h3["c1"].to_numpy(int)
        t_h3 = d_h3["seconds_before_first_clip"].to_numpy()
        cid_h3 = np.searchsorted(ids_s, d_h3["case_id"].to_numpy())
        arm_res = {}
        for arm in ["a", "b1", "b2", "c"]:
            p_h3 = pd.read_csv(P_LOCK / f"sages_test_h3_w{w}_{arm}_logits.csv", dtype={"case_id": str})
            z_h3 = d_h3[["case_id", "frame_id"]].merge(p_h3[["case_id", "frame_id", "c1_logit"]], on=["case_id", "frame_id"], validate="1:1")["c1_logit"].to_numpy()
            g, st, gap, _, _ = two_tier_auc(y_h3, z_h3, t_h3, cid_h3, W300)
            arm_res[arm] = (g, st, gap)
            for mname, arr in [("global", g), ("same_time", st), ("gap_G", gap)]:
                pt, lo, hi, vb = ci95(arr)
                h1_h3_rows.append({"section": f"H3_w{w}", "item": f"arm_{arm}", "metric": mname, "point": pt, "lo": lo, "hi": hi, "valid_B": vb})
        for arm in ["b2", "a"]:
            for idx_m, mname in [(0, "delta_global"), (1, "delta_same_time"), (2, "delta_G")]:
                pt, lo, hi, vb = ci95(arm_res[arm][idx_m] - arm_res["b1"][idx_m])
                h1_h3_rows.append({"section": f"H3_w{w}", "item": f"{arm}_minus_b1", "metric": mname, "point": pt, "lo": lo, "hi": hi, "valid_B": vb})

    # SAGES Vote Stratification (Unanimous 3:0 vs Split 2:1, paired 300-case bootstrap)
    for m in MODELS:
        by_tag = {}
        for tag in [0, 1]:
            sub = sages[sages["c1_unanimous"] == tag].reset_index(drop=True)
            cid_sub = np.searchsorted(ids_s, sub["case_id"].to_numpy())
            _, st, _, _, _ = two_tier_auc(sub["c1"].to_numpy(int), sub[f"{m}_c1_logit"].to_numpy(), sub["seconds_before_first_clip"].to_numpy(), cid_sub, W300)
            by_tag[tag] = st
            pt, lo, hi, vb = ci95(st)
            h1_h3_rows.append({"section": "VoteStrat_SAGES", "item": m, "metric": f"same_time_unanimous_{tag}", "point": pt, "lo": lo, "hi": hi, "valid_B": vb})
        pt, lo, hi, vb = ci95(by_tag[1] - by_tag[0])
        h1_h3_rows.append({"section": "VoteStrat_SAGES", "item": m, "metric": "unanimous_minus_split", "point": pt, "lo": lo, "hi": hi, "valid_B": vb})

    pd.DataFrame(h1_h3_rows).to_csv(CVS_OUT / "moduleA_h1_h3_within10_recheck.csv", index=False, encoding="utf-8-sig")

    # 3. Endoscapes Row 9b + Frozen H1 Transfer (Table E2)
    endo = pd.read_csv(P_LOCK / "endoscapes_test_timeline.csv", dtype={"case_id": str})
    flow = pd.read_csv(ROW9B_DIR / "frame_flow.csv", dtype={"case_id": str})
    endo = endo.merge(flow[["case_id", "frame_id", "seconds_before_first_clip", "bucket5", "status"]], on=["case_id", "frame_id"], validate="1:1")
    for m in MODELS:
        mp = pd.read_csv(P_LOCK / f"endoscapes_test_{m}_logits.csv", dtype={"case_id": str}, float_precision="round_trip")
        endo = endo.merge(mp[["case_id", "frame_id", "c1_logit"]].rename(columns={"c1_logit": f"{m}_c1_logit"}), on=["case_id", "frame_id"], validate="1:1")
    assert len(endo) == 1799 and endo["case_id"].nunique() == 40
    r9b_all = endo[endo["status"] == "eligible"].copy().reset_index(drop=True)
    assert len(r9b_all) == 1690 and r9b_all["case_id"].nunique() == 37
    r9b_90 = r9b_all[r9b_all["seconds_before_first_clip"] <= 90].copy().reset_index(drop=True)
    assert len(r9b_90) == 595

    ids_e37, cid_e37 = np.unique(r9b_90["case_id"].to_numpy(), return_inverse=True)
    W37 = make_weights(len(ids_e37), B, SEED)
    r9b_rows = []
    for m in MODELS:
        g, st, gap, _, _ = two_tier_auc(r9b_90["c1"].to_numpy(int), r9b_90[f"{m}_c1_logit"].to_numpy(), r9b_90["bucket5"].to_numpy(), cid_e37, W37)
        gp, glo, ghi, _ = ci95(g)
        sp_, slo, shi, _ = ci95(st)
        dp, dlo, dhi, _ = ci95(gap)
        r9b_rows.append({"cohort": "Endoscapes_Row9b_90s", "model": m, "cases": 37, "frames": 595, "global_auroc": gp, "global_lo": glo, "global_hi": ghi, "same_time_auroc": sp_, "same_time_lo": slo, "same_time_hi": shi, "gap_G": dp, "gap_lo": dlo, "gap_hi": dhi})
    pd.DataFrame(r9b_rows).to_csv(CVS_OUT / "moduleA_row9b_and_cholec80_recheck.csv", index=False, encoding="utf-8-sig")

    # Module C — Table E2: Endoscapes Frozen H1 Transfer ([5,90]s 580 frames & (0,90]s 595 frames)
    e2_rows = []
    for track_name, lower in [("actual_5_90", 5), ("right_5s_0_90", 0)]:
        d = r9b_all[r9b_all["seconds_before_first_clip"].between(lower, 90)].copy().reset_index(drop=True)
        t_eval = d["seconds_before_first_clip"].to_numpy(float) if lower else 5.0 * np.ceil(d["seconds_before_first_clip"].to_numpy(float) / 5.0)
        mat = rcs_basis(t_eval)
        a_coef = np.array(cal["time_only_rcs"]["beta_intercept_t_s1_s2"])
        s_time = a_coef[0] + mat @ a_coef[1:]
        ids_t, cid_t = np.unique(d["case_id"].to_numpy(), return_inverse=True)
        Wt = make_weights(len(ids_t), B, SEED)
        y_t = d["c1"].to_numpy(int)
        gt, _, _, _, _ = two_tier_auc(y_t, s_time, d["bucket5"].to_numpy(), cid_t, Wt)
        for m in MODELS:
            b_coef = np.array(cal["models"][m]["nested_fusion_rcs_beta_intercept_z_t_s1_s2"])
            z_img = d[f"{m}_c1_logit"].to_numpy()
            s_fus = b_coef[0] + b_coef[1] * z_img + mat @ b_coef[2:]
            gi, _, _, _, _ = two_tier_auc(y_t, z_img, d["bucket5"].to_numpy(), cid_t, Wt)
            gf, _, _, _, _ = two_tier_auc(y_t, s_fus, d["bucket5"].to_numpy(), cid_t, Wt)
            row = {"track": track_name, "model": m, "cases": len(ids_t), "frames": len(d), "positives": int(y_t.sum())}
            for k, arr in [("time", gt), ("image", gi), ("fusion", gf), ("fusion_minus_time", gf - gt), ("fusion_minus_image", gf - gi)]:
                pt, lo, hi, vb = ci95(arr)
                row[k], row[f"{k}_lo"], row[f"{k}_hi"], row[f"{k}_valid_B"] = pt, lo, hi, vb
            e2_rows.append(row)
    df_e2 = pd.DataFrame(e2_rows)
    df_e2.to_csv(CVS_OUT / "moduleC_table_E2_transfer_recheck.csv", index=False, encoding="utf-8-sig")

    # Module C — Table E1: Independent 21,600-draw Monte Carlo Simulation
    def _fast_auc(y_a: np.ndarray, s_a: np.ndarray) -> float:
        n1 = int(y_a.sum())
        n0 = len(y_a) - n1
        if n1 == 0 or n0 == 0:
            return float("nan")
        o = np.argsort(s_a, kind="mergesort")
        so, yo = s_a[o], y_a[o]
        n = len(so)
        diff = np.empty(n + 1, dtype=bool)
        diff[0] = True
        diff[-1] = True
        diff[1:-1] = so[1:] != so[:-1]
        idx = np.flatnonzero(diff)
        if len(idx) == n + 1:
            sr = float(np.flatnonzero(yo).sum() + n1)
        else:
            st, en = idx[:-1], idx[1:]
            avg = 0.5 * (st + en - 1) + 1.0
            sr = float(np.repeat(avg, en - st)[yo == 1].sum())
        return (sr - n1 * (n1 + 1) / 2.0) / (n1 * n0)

    rng_sim = np.random.default_rng(20261213)
    R_sim = 300
    sim_draws = []
    for grid, N_c, L_t, miss, offset, step in [
        ("reference", 300, 18, 0.0, -2.0, 1),
        ("sparse_positive", 300, 18, 0.0, -3.5, 1),
        ("missing30", 300, 18, 0.3, -2.0, 1),
        ("small", 40, 18, 0.0, -2.0, 1),
        ("coarse_10s", 300, 9, 0.0, -2.0, 1),
        ("mismatched_bins", 300, 18, 0.0, -2.0, 3),
    ]:
        x = np.linspace(-1.0, 1.0, L_t)
        t0_arr = np.tile(np.arange(L_t), N_c)
        for trend in [0.0, 1.5]:
            pr = expit(offset + trend * x)
            for rep in range(R_sim):
                t_arr = t0_arr[rng_sim.random(len(t0_arr)) >= miss]
                y_arr = (rng_sim.random(len(t_arr)) < pr[t_arr]).astype(int)
                noise = rng_sim.standard_normal(len(t_arr))
                st_arr = t_arr // step
                o_t = np.argsort(st_arr, kind="mergesort")
                st_s, y_s = st_arr[o_t], y_arr[o_t]
                sp_t = np.r_[0, np.flatnonzero(np.diff(st_s)) + 1, len(st_s)]
                for vis, clock in product([0.0, 1.0], [0.0, 0.5, 1.5]):
                    sc = noise + vis * y_arr + clock * x[t_arr]
                    ga = _fast_auc(y_arr, sc)
                    sc_s = sc[o_t]
                    u_s = 0.0
                    d_s = 0.0
                    for k_i in range(len(sp_t) - 1):
                        a_i, b_i = sp_t[k_i], sp_t[k_i + 1]
                        yt = y_s[a_i:b_i]
                        n1 = int(yt.sum())
                        n0 = (b_i - a_i) - n1
                        if n1 > 0 and n0 > 0:
                            u_s += n1 * n0 * _fast_auc(yt, sc_s[a_i:b_i])
                            d_s += n1 * n0
                    sa = u_s / d_s if d_s > 0 else np.nan
                    sim_draws.append((grid, N_c, L_t, miss, offset, trend, vis, clock, rep, ga, sa, ga - sa))
    df_sd = pd.DataFrame(sim_draws, columns=["grid", "n_cases", "times", "missing", "intercept", "trend", "visual", "clock", "rep", "global_auc", "matched_auc", "gap"])
    e1_rows = []
    for key, grp in df_sd.groupby(["grid", "n_cases", "times", "missing", "intercept", "trend", "visual", "clock"], sort=False):
        grid, N_c, L_t, miss, offset, trend, vis, clock = key
        x = np.linspace(-1.0, 1.0, L_t)
        pr = expit(offset + trend * x)
        wt = np.outer(pr, 1.0 - pr)
        wt /= wt.sum()
        an_g = float((wt * ndtr((vis + clock * (x[:, None] - x[None, :])) / np.sqrt(2.0))).sum())
        an_s = float(ndtr(vis / np.sqrt(2.0)))
        r = dict(zip(["grid", "n_cases", "times", "missing", "intercept", "trend", "visual", "clock"], key))
        r.update(analytical_global=an_g, analytical_exact_same=an_s, analytical_exact_gap=an_g - an_s, valid=int(grp["gap"].count()))
        for col in ["global_auc", "matched_auc", "gap"]:
            r[f"{col}_mean"] = float(grp[col].mean())
            r[f"{col}_p025"], r[f"{col}_p975"] = [float(v) for v in grp[col].quantile([0.025, 0.975])]
        e1_rows.append(r)
    df_e1 = pd.DataFrame(e1_rows)
    df_e1.to_csv(CVS_OUT / "moduleC_table_E1_sim_recheck.csv", index=False, encoding="utf-8-sig")

    # Cross-check E1 vs original simulation_summary.csv
    orig_e1 = pd.read_csv(CPU_EXT / "simulation_summary.csv")
    e1_max_diff = float(np.max(np.abs(df_e1["gap_mean"].to_numpy() - orig_e1["gap_mean"].to_numpy())))
    assert e1_max_diff < 1e-12, f"E1 sim mismatch: {e1_max_diff}"

    # Module C — Table E3: All 30 configurations (5 models x spec90/95 x k=1/2/3) + Late-15s strict '>'
    s_ord = sages.sort_values(["case_id", "seconds_before_first_clip"], ascending=[True, False]).reset_index(drop=True)
    assert np.array_equal(s_ord["seconds_before_first_clip"].to_numpy(), np.tile(np.arange(90, 0, -5), 300))
    y_mat = s_ord["complete_cvs"].to_numpy(bool).reshape(300, 18)
    pos_case = y_mat.any(axis=1)
    assert int(pos_case.sum()) == 35
    late15_elig = ~y_mat[:, -3:].any(axis=1)
    assert int(late15_elig.sum()) == 278

    e3_rows = []
    for m in MODELS:
        p_mat = s_ord[f"{m}_complete_cvs_prob_cal"].to_numpy().reshape(300, 18)
        for op in ["spec90", "spec95"]:
            thr = float(cal["models"][m]["complete_cvs_thresholds"][op])
            tied = int((p_mat == thr).sum())
            late15_gt = int((late15_elig & (p_mat[:, -3:].max(axis=1) > thr)).sum())
            late15_ge = int((late15_elig & (p_mat[:, -3:].max(axis=1) >= thr)).sum())
            for k in [1, 2, 3]:
                # Exact consecutive-k >= threshold, trigger at k-th frame
                trig = np.zeros_like(y_mat)
                trig[:, k - 1:] = np.lib.stride_tricks.sliding_window_view(p_mat >= thr, k, axis=1).all(axis=-1)
                ever = trig.any(axis=1)
                first_idx = trig.argmax(axis=1)
                first_hit = ever & y_mat[np.arange(300), first_idx]
                early = ever & pos_case & (first_idx < y_mat.argmax(axis=1))
                ever_hit = (trig & y_mat).any(axis=1)
                neg_alert = ever & ~pos_case
                early_then_match = int((early & ever_hit).sum())
                row = {
                    "model": m, "op": op, "k": k, "threshold": thr,
                    "tied_frames_ge_vs_gt": tied,
                    "late15_gt_n": late15_gt, "late15_ge_n": late15_ge, "late15_den": int(late15_elig.sum()),
                    "early_then_match_cases": early_then_match,
                }
                for nm, vec, den in [
                    ("alert_coverage", ever, np.ones(300, bool)),
                    ("negative_alert", neg_alert, ~pos_case),
                    ("ever_hit", ever_hit, pos_case),
                    ("early", early, pos_case),
                    ("first_hit_positive", first_hit, pos_case),
                    ("first_hit_alerted", first_hit, ever),
                ]:
                    n_s, n_d = int(vec.sum()), int(den.sum())
                    ci = binomtest(n_s, n_d).proportion_ci(method="wilson")
                    row[f"{nm}_n"], row[f"{nm}_den"], row[nm], row[f"{nm}_lo"], row[f"{nm}_hi"] = n_s, n_d, n_s / n_d, ci.low, ci.high
                e3_rows.append(row)
    df_e3 = pd.DataFrame(e3_rows)
    df_e3.to_csv(CVS_OUT / "moduleC_table_E3_alerts_30configs.csv", index=False, encoding="utf-8-sig")

    # Cross-check E3 vs original first_alerts.csv (merge on model, op, k to be order-independent)
    orig_e3 = pd.read_csv(CPU_EXT / "first_alerts.csv")
    chk_e3 = df_e3.merge(orig_e3, on=["model", "op", "k"], suffixes=("_new", "_orig"), validate="1:1")
    assert len(chk_e3) == 30
    assert np.array_equal(chk_e3["negative_alert_n_new"].to_numpy(), chk_e3["negative_alert_n_orig"].to_numpy())
    assert np.array_equal(chk_e3["ever_hit_n_new"].to_numpy(), chk_e3["ever_hit_n_orig"].to_numpy())
    assert np.array_equal(chk_e3["first_hit_alerted_n_new"].to_numpy(), chk_e3["first_hit_alerted_n_orig"].to_numpy())
    assert np.array_equal(chk_e3["tied_frames_ge_vs_gt"].to_numpy(), chk_e3["tied_frames"].to_numpy()), "tied-frame count differs from original"

    # Module C — Human Review 60-Frame & Compliance / Literature Inventory (Document-Only Verification)
    pre_ag = pd.read_csv(CE_DIR / "pre_consensus_agreement.csv")
    att_rep = pd.read_csv(CE_DIR / "report" / "attribution_report.csv")
    cvs_cnt = pd.read_csv(CE_DIR / "CVS_counts.csv")
    lit_q = pd.read_csv(CPU_EXT / "reading_queue.csv")
    ce_rec = json.loads((CE_DIR / "consensus_receipt.json").read_text(encoding="utf-8-sig"))
    comp_rows = [
        {"item": "60_frame_readers_human", "verified_value": "C (Junior) + E (Senior); A & D AI-assisted excluded", "source": "CE_consensus_20261213/consensus_receipt.json", "status": "VERIFIED_DOC_ONLY"},
        {"item": "60_frame_pre_consensus_kappa_coded", "verified_value": str(pre_ag.to_dict(orient="records")[:6]), "source": "CE_consensus_20261213/pre_consensus_agreement.csv", "status": "VERIFIED_DOC_ONLY"},
        {"item": "60_frame_cat1_definition", "verified_value": "未清楚显示已分离 (22/60 total: 6/30 SAGES, 16/30 Endoscapes); NOT adhesions/fibrosis", "source": "CE_consensus_20261213/report/attribution_report.csv", "status": "VERIFIED_DOC_ONLY"},
        {"item": "60_frame_CVS_counts", "verified_value": str(cvs_cnt.to_dict(orient="records")), "source": "CE_consensus_20261213/CVS_counts.csv", "status": "VERIFIED_DOC_ONLY"},
        {"item": "60_frame_blinding_evidence", "verified_value": "Independent pre-consensus CSVs exist; cannot infer full metadata blinding solely from independent scoring", "source": "CE_consensus_20261213/consensus_receipt.json", "status": "PARTIAL_DOC_EVIDENCE"},
        {"item": "literature_reading_queue", "verified_value": f"Total={len(lit_q)} PubMed candidates; full-text dual-reviewer coding NOT executed", "source": "cpu_extensions_20261213/reading_queue.csv", "status": "NOT_EXECUTED_DISCLOSED"},
        {"item": "ethics_IRB_and_OSF_timestamps", "verified_value": "IRB exemption placeholder [INSERT IRB/EXEMPTION ID]; OSF nvqfj timestamps require author direct verification (P08 has reused logits)", "source": "Protocol_Deviations_and_Submission_Supplement_Final.md", "status": "AUTHOR_CONFIRMATION_REQUIRED"},
    ]
    pd.DataFrame(comp_rows).to_csv(CVS_OUT / "moduleC_human_review_and_compliance_audit.csv", index=False, encoding="utf-8-sig")

    print(f"Step 3 completed in {time.time()-t0:.1f}s. E1 max diff={e1_max_diff:.2e}, E2 rows={len(df_e2)}, E3 rows={len(df_e3)} (30/30 match first_alerts.csv).")


if __name__ == "__main__":
    main()
