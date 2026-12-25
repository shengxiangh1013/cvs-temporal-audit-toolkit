"""Pure-CPU execution of GPT-recommended high-value clinical & methodological add-on audits:
  1. Case-level false-positive alerts, premature alerts, lead-time distribution,
     and consecutive-frame persistence filtering (k = 1, 2, 3) across Direct & Conjunction methods
     under locked OOF thresholds (spec90, spec95, youden).
  2. Label aggregation sensitivity analysis: Rule A (single-rater conjunction -> majority)
     vs Rule B (per-criterion majority -> conjunction) on SAGES test & Endoscapes2023.
  3. SAGES test subgroup generalization audit across Robotic/Laparoscopic, ICG, IOC,
     Device, Country, and Rater Agreement (unanimous vs discordant).

Strictly read-only on frozen predictions and locked OOF thresholds. Zero GPU, zero retraining.
"""
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import pandas as pd


ROOT = Path(r'd:\codex\胆道镜模型')
OUT_DIR = ROOT / 'results_gpt_addons'
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 20261205


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(np.asarray(z, dtype=np.float64), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float | None, float | None]:
    if n == 0:
        return None, None
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def ece_15bin(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(y, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = np.clip(np.digitize(p, edges[1:-1], right=False), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += (m.sum() / len(y)) * abs(float(p[m].mean()) - float(y[m].mean()))
    return float(ece)


def brier(probs: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((np.asarray(probs, dtype=np.float64) - np.asarray(y, dtype=np.float64)) ** 2))


def fast_case_bootstrap_auroc_ap(cases: np.ndarray, y: np.ndarray, score: np.ndarray) -> dict:
    uniq, inv = np.unique(cases.astype(str), return_inverse=True)
    n_cases = len(uniq)
    y = np.asarray(y, dtype=np.int64)
    sc = np.asarray(score, dtype=np.float64)
    order = np.argsort(sc, kind='stable')
    ranked = sc[order]
    tie_starts = np.r_[0, np.flatnonzero(ranked[1:] != ranked[:-1]) + 1]
    y_ord, c_ord = y[order], inv[order]

    def calc(mult):
        w = mult[c_ord]
        pos = np.add.reduceat(w * y_ord, tie_starts).astype(np.float64)
        neg = np.add.reduceat(w * (1 - y_ord), tie_starts).astype(np.float64)
        tp_tot, tn_tot = pos.sum(), neg.sum()
        if tp_tot == 0.0 or tn_tot == 0.0:
            return None, None
        auroc = float(pos @ (np.cumsum(neg) - 0.5 * neg)) / (tp_tot * tn_tot)
        pr = pos[::-1]
        nr = neg[::-1]
        tp_c = np.cumsum(pr)
        fp_c = np.cumsum(nr)
        prec = tp_c / np.maximum(tp_c + fp_c, 1e-12)
        ap = float(np.sum(prec * pr) / tp_tot)
        return auroc, ap

    pt_a, pt_ap = calc(np.ones(n_cases, dtype=np.int64))
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    as_, aps_ = [], []
    for _ in range(BOOTSTRAP_DRAWS):
        m = np.bincount(rng.integers(n_cases, size=n_cases), minlength=n_cases)
        a, ap = calc(m)
        if a is not None:
            as_.append(a)
            aps_.append(ap)
    a_lo, a_hi = (np.quantile(as_, (0.025, 0.975)).tolist() if as_ else (None, None))
    ap_lo, ap_hi = (np.quantile(aps_, (0.025, 0.975)).tolist() if aps_ else (None, None))
    return {
        'auroc': pt_a, 'auroc_lo': a_lo, 'auroc_hi': a_hi,
        'ap': pt_ap, 'ap_lo': ap_lo, 'ap_hi': ap_hi,
    }


def same_time_auroc(cases: np.ndarray, times: np.ndarray, y: np.ndarray, score: np.ndarray) -> float | None:
    y = np.asarray(y, dtype=np.int64)
    sc = np.asarray(score, dtype=np.float64)
    u_tot = 0.0
    p_tot = 0.0
    for t in np.unique(times):
        m = times == t
        yt = y[m]
        st = sc[m]
        if yt.sum() == 0 or (1 - yt).sum() == 0:
            continue
        order = np.argsort(st, kind='stable')
        ranked = st[order]
        ts = np.r_[0, np.flatnonzero(ranked[1:] != ranked[:-1]) + 1]
        yo = yt[order]
        pos = np.add.reduceat(yo, ts).astype(np.float64)
        neg = np.add.reduceat(1 - yo, ts).astype(np.float64)
        u_tot += float(pos @ (np.cumsum(neg) - 0.5 * neg))
        p_tot += float(pos.sum() * neg.sum())
    return (u_tot / p_tot) if p_tot > 0 else None


def consecutive_alerts(binary_seq: np.ndarray, k: int) -> np.ndarray:
    """Return boolean array where alert fires iff current & previous k-1 frames are all 1."""
    if k <= 1:
        return binary_seq.astype(bool)
    out = np.zeros(len(binary_seq), dtype=bool)
    run = 0
    for i, v in enumerate(binary_seq):
        if v:
            run += 1
            if run >= k:
                out[i] = True
        else:
            run = 0
    return out


def eval_case_level_alerts(df: pd.DataFrame, prob_col: str, y_col: str, time_col: str, thresh: float, k: int, is_countdown_time: bool) -> tuple[dict, list[dict]]:
    """Evaluate case-level FP, detection, premature alert, lead time, and false-alert counts."""
    neg_cases = 0
    fp_cases = 0
    fp_counts_all_neg = []
    fp_counts_among_fp = []

    pos_cases = 0
    detected_any_pos_frame = 0
    detected_any_alert = 0
    premature_cases = 0
    lead_times = []
    lead_records = []

    for cid, grp in df.groupby('case_id', sort=True):
        # Chronological order: for SAGES countdown seconds_before_first_clip (90 -> 5), sort descending;
        # for Endoscapes time_seconds, sort ascending.
        g = grp.sort_values(time_col, ascending=(not is_countdown_time)).reset_index(drop=True)
        y = g[y_col].to_numpy(dtype=np.int64)
        p = g[prob_col].to_numpy(dtype=np.float64)
        t_raw = g[time_col].to_numpy(dtype=np.float64)
        # Convert to chronological seconds (increasing with time)
        t_chrono = -t_raw if is_countdown_time else t_raw

        raw_pos = (p >= thresh).astype(np.int64)
        alerts = consecutive_alerts(raw_pos, k)

        if y.sum() == 0:
            neg_cases += 1
            n_al = int(alerts.sum())
            fp_counts_all_neg.append(n_al)
            if n_al > 0:
                fp_cases += 1
                fp_counts_among_fp.append(n_al)
        else:
            pos_cases += 1
            first_gt_idx = int(np.flatnonzero(y == 1)[0])
            if (alerts & (y == 1)).any():
                detected_any_pos_frame += 1
            if alerts.any():
                detected_any_alert += 1
                first_al_idx = int(np.flatnonzero(alerts)[0])
                if first_al_idx < first_gt_idx:
                    premature_cases += 1
                    lead_sec = float(t_chrono[first_gt_idx] - t_chrono[first_al_idx])
                    lead_times.append(lead_sec)
                    lead_records.append({
                        'case_id': cid,
                        'first_alert_time': float(t_raw[first_al_idx]),
                        'first_gt_pos_time': float(t_raw[first_gt_idx]),
                        'lead_seconds': lead_sec,
                    })

    fpr_lo, fpr_hi = wilson_ci(fp_cases, neg_cases)
    det_lo, det_hi = wilson_ci(detected_any_pos_frame, pos_cases)
    pre_lo, pre_hi = wilson_ci(premature_cases, pos_cases)

    summary = {
        'neg_cases': neg_cases,
        'fp_cases': fp_cases,
        'case_fpr': fp_cases / neg_cases if neg_cases else None,
        'case_fpr_ci95_lo': fpr_lo,
        'case_fpr_ci95_hi': fpr_hi,
        'fp_alerts_per_neg_case_mean': float(np.mean(fp_counts_all_neg)) if fp_counts_all_neg else None,
        'fp_alerts_per_neg_case_median': float(np.median(fp_counts_all_neg)) if fp_counts_all_neg else None,
        'fp_alerts_per_neg_case_max': int(np.max(fp_counts_all_neg)) if fp_counts_all_neg else 0,
        'fp_alerts_among_fp_cases_median': float(np.median(fp_counts_among_fp)) if fp_counts_among_fp else None,
        'fp_alerts_among_fp_cases_mean': float(np.mean(fp_counts_among_fp)) if fp_counts_among_fp else None,
        'pos_cases': pos_cases,
        'detected_pos_frame_cases': detected_any_pos_frame,
        'case_detection_rate': detected_any_pos_frame / pos_cases if pos_cases else None,
        'case_detection_ci95_lo': det_lo,
        'case_detection_ci95_hi': det_hi,
        'premature_alert_cases': premature_cases,
        'premature_alert_rate': premature_cases / pos_cases if pos_cases else None,
        'premature_ci95_lo': pre_lo,
        'premature_ci95_hi': pre_hi,
        'lead_time_sec_median': float(np.median(lead_times)) if lead_times else None,
        'lead_time_sec_p25': float(np.quantile(lead_times, 0.25)) if lead_times else None,
        'lead_time_sec_p75': float(np.quantile(lead_times, 0.75)) if lead_times else None,
        'lead_time_sec_max': float(np.max(lead_times)) if lead_times else None,
    }
    return summary, lead_records


def main():
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load Method 2 locked parameters (exact locked OOF affine params & spec90/spec95/youden thresholds!)
    m2_manifest = json.loads((ROOT / 'results_method2_conjunction/audit_manifest_method2.json').read_text(encoding='utf-8'))
    locked = m2_manifest['locked_parameters']

    # Load timelines & metadata
    p1 = ROOT / 'final_results/06_predictions/primary_osf_locked'
    p2 = ROOT / 'final_results/06_predictions/sensitivity_amd_518'
    sages_tl = pd.read_csv(p1 / 'sages_test_timeline.csv', dtype={'case_id': str, 'video_name': str})
    sages_tl['complete_cvs_ruleB'] = ((sages_tl['c1'] == 1) & (sages_tl['c2'] == 1) & (sages_tl['c3'] == 1)).astype(int)
    sages_meta = pd.read_csv(ROOT / 'gemini_supplement_flat/sages_test_case_metadata.csv', dtype={'video_name': str})
    sages_tl = sages_tl.merge(sages_meta, on='video_name', how='left', validate='many_to_one')

    endo_tl = pd.read_csv(p1 / 'endoscapes_test_timeline.csv', dtype={'case_id': str, 'video_name': str})
    endo_tl['complete_cvs_ruleB'] = ((endo_tl['c1'] == 1) & (endo_tl['c2'] == 1) & (endo_tl['c3'] == 1)).astype(int)

    model_files = {
        'EndoViT_Standard': (p1 / 'sages_test_EndoViT_Standard_logits.csv', p1 / 'endoscapes_test_EndoViT_Standard_logits.csv'),
        'EndoViT_IPW': (p1 / 'sages_test_EndoViT_IPW_logits.csv', p1 / 'endoscapes_test_EndoViT_IPW_logits.csv'),
        'EndoViT_GlobalWeight': (p1 / 'sages_test_EndoViT_GlobalWeight_logits.csv', p1 / 'endoscapes_test_EndoViT_GlobalWeight_logits.csv'),
        'ConvNeXt_Base': (p1 / 'sages_test_ConvNeXt_Base_logits.csv', p1 / 'endoscapes_test_ConvNeXt_Base_logits.csv'),
        'DINOv2_Large_336': (p1 / 'sages_test_DINOv2_Large_logits.csv', p1 / 'endoscapes_test_DINOv2_Large_logits.csv'),
        'DINOv2_Large_518': (p2 / 'sages_test_DINOv2_Large_logits.csv', p2 / 'endoscapes_test_DINOv2_Large_logits.csv'),
    }

    def load_enriched(tl_df: pd.DataFrame, pred_path: Path, mname: str) -> pd.DataFrame:
        pr = pd.read_csv(pred_path, dtype={'case_id': str, 'video_name': str}, float_precision='round_trip')
        df = tl_df.merge(
            pr[['case_id', 'frame_id', 'c1_logit', 'c2_logit', 'c3_logit', 'complete_cvs_logit', 'c1_prob_cal', 'complete_cvs_prob_cal']],
            on=['case_id', 'frame_id'], how='inner', validate='one_to_one',
        )
        aff = locked[mname]['affine_params_full_oof']
        p1_r, p2_r, p3_r = sigmoid(df['c1_logit']), sigmoid(df['c2_logit']), sigmoid(df['c3_logit'])
        p1_a = sigmoid(aff['c1']['a'] * df['c1_logit'] + aff['c1']['b'])
        p2_a = sigmoid(aff['c2']['a'] * df['c2_logit'] + aff['c2']['b'])
        p3_a = sigmoid(aff['c3']['a'] * df['c3_logit'] + aff['c3']['b'])
        df['p_Direct'] = df['complete_cvs_prob_cal']
        df['p_Prod'] = p1_r * p2_r * p3_r
        df['p_Min'] = np.minimum(np.minimum(p1_r, p2_r), p3_r)
        df['p_Affine+Prod'] = p1_a * p2_a * p3_a
        df['p_Affine+Min'] = np.minimum(np.minimum(p1_a, p2_a), p3_a)
        return df

    # =========================================================================
    # AUDIT 1: Case-level false-positive alerts, premature alerts & persistence
    # =========================================================================
    print('=== [1/3] Running Audit 1: Case-level alerts, lead-time & consecutive-frame persistence ===', flush=True)
    case_rows = []
    lead_rows = []
    methods_a1 = ('Direct', 'Prod', 'Min', 'Affine+Prod', 'Affine+Min')

    for mname, (s_path, e_path) in model_files.items():
        for coh_name, tl_df, p_path, t_col, is_cd in (
            ('SAGES_test', sages_tl, s_path, 'seconds_before_first_clip', True),
            ('Endoscapes2023', endo_tl, e_path, 'time_seconds', False),
        ):
            df = load_enriched(tl_df, p_path, mname)
            for meth in methods_a1:
                for op in ('spec90', 'spec95', 'youden'):
                    th = locked[mname]['locked_thresholds_sages_oof'][meth][op]
                    for k in (1, 2, 3):
                        summ, lrecs = eval_case_level_alerts(df, f'p_{meth}', 'complete_cvs', t_col, th, k, is_cd)
                        case_rows.append({
                            'cohort': coh_name, 'model': mname, 'method': meth,
                            'operating_point': op, 'threshold': th, 'consecutive_k': k,
                            **summ,
                        })
                        if coh_name == 'SAGES_test' and op == 'spec90' and k == 1 and meth in ('Direct', 'Affine+Prod'):
                            for lr in lrecs:
                                lead_rows.append({'cohort': coh_name, 'model': mname, 'method': meth, 'operating_point': op, 'consecutive_k': k, **lr})

    df_case = pd.DataFrame(case_rows)
    df_case.to_csv(OUT_DIR / 'case_level_alerts_and_persistence.csv', index=False, encoding='utf-8')
    pd.DataFrame(lead_rows).to_csv(OUT_DIR / 'case_level_lead_time_details.csv', index=False, encoding='utf-8')

    # =========================================================================
    # AUDIT 2: Label aggregation Rule A vs Rule B sensitivity
    # =========================================================================
    print('=== [2/3] Running Audit 2: Label aggregation sensitivity (Rule A vs Rule B) ===', flush=True)
    rule_rows = []
    for coh_name, tl_df, t_col, is_cd in (
        ('SAGES_test', sages_tl, 'seconds_before_first_clip', True),
        ('Endoscapes2023', endo_tl, 'time_seconds', False),
    ):
        for mname, (s_path, e_path) in model_files.items():
            df = load_enriched(tl_df, s_path if coh_name == 'SAGES_test' else e_path, mname)
            cases = df['case_id'].to_numpy(dtype=str)
            for meth in ('Direct', 'Prod', 'Affine+Prod'):
                p_col = f'p_{meth}'
                probs = df[p_col].to_numpy(dtype=np.float64)
                th90 = locked[mname]['locked_thresholds_sages_oof'][meth]['spec90']
                for rname, ycol in (('Rule_A_Formal', 'complete_cvs'), ('Rule_B_PerCrit_Conj', 'complete_cvs_ruleB')):
                    y = df[ycol].to_numpy(dtype=np.int64)
                    b = fast_case_bootstrap_auroc_ap(cases, y, probs)
                    cs, _ = eval_case_level_alerts(df, p_col, ycol, t_col, th90, 1, is_cd)
                    rule_rows.append({
                        'cohort': coh_name, 'model': mname, 'method': meth, 'label_rule': rname,
                        'pos_frames': int(y.sum()), 'pos_rate_pct': 100.0 * y.mean(),
                        'auroc': b['auroc'], 'auroc_ci95_lo': b['auroc_lo'], 'auroc_ci95_hi': b['auroc_hi'],
                        'ap': b['ap'], 'ap_ci95_lo': b['ap_lo'], 'ap_ci95_hi': b['ap_hi'],
                        'brier': brier(probs, y), 'ece_15bin': ece_15bin(probs, y, 15),
                        'case_fpr_spec90': cs['case_fpr'], 'case_det_spec90': cs['case_detection_rate'],
                        'neg_cases': cs['neg_cases'], 'pos_cases': cs['pos_cases'],
                    })

    df_rule = pd.DataFrame(rule_rows)
    # Add rank within each (cohort, method, label_rule) by AUROC & AP
    df_rule['rank_auroc'] = df_rule.groupby(['cohort', 'method', 'label_rule'])['auroc'].rank(ascending=False, method='min').astype(int)
    df_rule['rank_ap'] = df_rule.groupby(['cohort', 'method', 'label_rule'])['ap'].rank(ascending=False, method='min').astype(int)
    df_rule.to_csv(OUT_DIR / 'label_aggregation_rule_a_vs_b.csv', index=False, encoding='utf-8')

    # =========================================================================
    # AUDIT 3: SAGES test subgroup generalization (platform, ICG, IOC, device, country, consensus)
    # =========================================================================
    print('=== [3/3] Running Audit 3: SAGES test subgroup generalization ===', flush=True)
    sub_rows = []
    sub_models = ('DINOv2_Large_336', 'ConvNeXt_Base', 'EndoViT_Standard')
    loaded_sages = {m: load_enriched(sages_tl, model_files[m][0], m) for m in sub_models}

    subgroup_vars = [
        ('robotic', {0: 'Laparoscopic (0)', 1: 'Robotic (1)'}),
        ('icg', {0: 'Non-ICG (0)', 1: 'ICG (1)'}),
        ('ioc', {0: 'Non-IOC (0)', 1: 'IOC (1)'}),
        ('device', None),
        ('country', None),
        ('c1_unanimous', {1: 'Unanimous (3:0/0:3)', 0: 'Discordant (2:1)'}),
    ]

    for var, label_map in subgroup_vars:
        vals = sorted(sages_tl[var].dropna().unique().tolist())
        for val in vals:
            lbl = label_map[val] if label_map and val in label_map else f'{var}={val}'
            for mname in sub_models:
                df = loaded_sages[mname]
                sub = df.loc[df[var] == val]
                n_cases = int(sub['case_id'].nunique())
                n_frames = len(sub)
                n_pos_c1 = int(sub['c1'].sum())
                n_pos_full = int(sub['complete_cvs'].sum())
                c1_boot = fast_case_bootstrap_auroc_ap(sub['case_id'].to_numpy(), sub['c1'].to_numpy(), sub['c1_logit'].to_numpy()) if n_pos_c1 > 0 and n_pos_c1 < n_frames else {'auroc': None, 'auroc_lo': None, 'auroc_hi': None, 'ap': None}
                st_c1 = same_time_auroc(sub['case_id'].to_numpy(), sub['seconds_before_first_clip'].to_numpy(), sub['c1'].to_numpy(), sub['c1_logit'].to_numpy()) if var != 'c1_unanimous' else None
                full_boot = fast_case_bootstrap_auroc_ap(sub['case_id'].to_numpy(), sub['complete_cvs'].to_numpy(), sub['p_Direct'].to_numpy()) if n_pos_full > 0 and n_pos_full < n_frames else {'auroc': None, 'auroc_lo': None, 'auroc_hi': None, 'ap': None}
                sub_rows.append({
                    'subgroup_var': var, 'subgroup_value': str(val), 'subgroup_label': lbl,
                    'small_sample_flag_lt15_cases': (n_cases < 15),
                    'model': mname, 'n_cases': n_cases, 'n_frames': n_frames,
                    'c1_pos_frames': n_pos_c1, 'c1_global_auroc': c1_boot['auroc'],
                    'c1_global_ci95_lo': c1_boot['auroc_lo'], 'c1_global_ci95_hi': c1_boot['auroc_hi'],
                    'c1_same_time_auroc': st_c1,
                    'c1_ece_15bin': ece_15bin(sub['c1_prob_cal'].to_numpy(), sub['c1'].to_numpy()),
                    'c1_brier': brier(sub['c1_prob_cal'].to_numpy(), sub['c1'].to_numpy()),
                    'complete_cvs_pos_frames': n_pos_full,
                    'complete_cvs_auroc': full_boot['auroc'],
                })

    df_sub = pd.DataFrame(sub_rows)
    df_sub.to_csv(OUT_DIR / 'sages_test_subgroup_generalization.csv', index=False, encoding='utf-8')

    elapsed = time.perf_counter() - t0
    out_files = [
        OUT_DIR / 'case_level_alerts_and_persistence.csv',
        OUT_DIR / 'case_level_lead_time_details.csv',
        OUT_DIR / 'label_aggregation_rule_a_vs_b.csv',
        OUT_DIR / 'sages_test_subgroup_generalization.csv',
    ]
    manifest = {
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'compute_device': 'CPU_ONLY',
        'bootstrap_draws': BOOTSTRAP_DRAWS,
        'bootstrap_seed': BOOTSTRAP_SEED,
        'elapsed_seconds': round(elapsed, 2),
        'output_sha256': {p.name: sha256_file(p) for p in out_files},
    }
    (OUT_DIR / 'audit_manifest_gpt_addons.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(f'\n=== ALL 3 GPT ADD-ON AUDITS COMPLETE IN {elapsed:.1f}s ===', flush=True)


if __name__ == '__main__':
    main()
