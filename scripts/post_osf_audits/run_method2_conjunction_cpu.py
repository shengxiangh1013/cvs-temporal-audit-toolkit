"""Pure-CPU Compositional Conjunction Inference (Method 2) & Affine+Conjunction (Method 1+2).

Strictly zero GPU use, zero backbone retraining, zero test-set leakage:
  - All affine calibration parameters (a_k, b_k) and operating thresholds (spec90, spec95, youden)
    are fitted and locked STRICTLY on SAGES 5-fold OOF (using 5-fold cross-fitting for OOF itself).
  - Transferred with zero tuning to SAGES_test, Endoscapes2023, and Cholec80-CVS.
"""
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 42
ROOT = Path(r'd:\codex\胆道镜模型')
OUT_DIR = ROOT / 'results_method2_conjunction'
OOF_CACHE = OUT_DIR / '_oof_cache'


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(np.asarray(z, dtype=np.float64), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def fit_affine_1d(z: np.ndarray, y: np.ndarray, max_iter: int = 100) -> tuple[float, float]:
    """Unregularized MLE logistic regression p = sigmoid(a * z + b) via Newton-Raphson IRLS."""
    z = np.asarray(z, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    Xd = np.column_stack([z, np.ones(len(z), dtype=np.float64)])
    beta = np.array([1.0, 0.0], dtype=np.float64)
    reg = np.diag([1e-10, 0.0])
    for _ in range(max_iter):
        eta = np.clip(Xd @ beta, -35.0, 35.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        w = np.maximum(p * (1.0 - p), 1e-12)
        grad = Xd.T @ (p - y) + reg @ beta
        hess = (Xd.T * w) @ Xd + reg
        step = np.linalg.solve(hess, grad)
        beta -= step
        if np.max(np.abs(step)) < 1e-11:
            break
    return float(beta[0]), float(beta[1])


def lock_thresholds(probs: np.ndarray, y: np.ndarray) -> dict:
    probs = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    neg = np.sort(probs[y == 0])
    assert len(neg) > 0
    # Smallest threshold t such that mean(neg < t) >= target_spec (or mean(neg <= t) >= target_spec)
    # Using strict >= threshold for positive call (pred = probs >= t): specificity = mean(neg < t)
    def spec_thresh(target: float) -> float:
        idx = int(math.ceil(target * len(neg)))
        if idx >= len(neg):
            return float(neg[-1] + 1e-12)
        return float(neg[max(0, idx - 1)])

    order = np.argsort(-probs)
    p_s = probs[order]
    y_s = y[order]
    tp = np.cumsum(y_s == 1)
    fp = np.cumsum(y_s == 0)
    tpr = tp / max(1, int((y == 1).sum()))
    fpr = fp / max(1, int((y == 0).sum()))
    youden_t = float(p_s[int(np.argmax(tpr - fpr))])
    return {
        'spec90': spec_thresh(0.90),
        'spec95': spec_thresh(0.95),
        'youden': youden_t,
    }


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


def brier_score(probs: np.ndarray, y: np.ndarray) -> float:
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    return float(np.mean((p - y) ** 2))


def fast_weighted_auroc_ap(y: np.ndarray, score: np.ndarray, sample_weight: np.ndarray) -> tuple[float | None, float | None]:
    mask = sample_weight > 0
    yw = y[mask]
    sw = sample_weight[mask]
    if yw.sum() == 0 or (1 - yw).sum() == 0:
        return None, None
    sc = score[mask]
    auroc = float(roc_auc_score(yw, sc, sample_weight=sw))
    ap = float(average_precision_score(yw, sc, sample_weight=sw))
    return auroc, ap


def paired_case_bootstrap(cases: np.ndarray, y: np.ndarray, scores_dict: dict[str, np.ndarray], baseline_key: str = 'Direct') -> dict:
    """Case-level paired bootstrap (B=2000, seed=42) for AUROC, AP, and deltas vs Direct."""
    uniq, inv = np.unique(cases.astype(str), return_inverse=True)
    n_cases = len(uniq)
    y = np.asarray(y, dtype=np.int64)
    methods = list(scores_dict.keys())

    # Pre-sort indices for fast exact weighted AUROC/AP per case multiplicity
    # Using sklearn with sample_weight on case-level multiplicity is exact and fast for <= 71k rows
    # Optimization: group identical (case, frame) is already 1 row; for 71k rows B=2000, pre-plan AUROC via rank buckets!
    plans = {}
    for m in methods:
        sc = np.asarray(scores_dict[m], dtype=np.float64)
        order = np.argsort(sc, kind='stable')
        ranked = sc[order]
        tie_starts = np.r_[0, np.flatnonzero(ranked[1:] != ranked[:-1]) + 1]
        plans[m] = (y[order], inv[order], tie_starts)

    def fast_auroc_ap_from_plan(plan_tuple, mult):
        y_ord, c_ord, tie_starts = plan_tuple
        w = mult[c_ord]
        pos = np.add.reduceat(w * y_ord, tie_starts).astype(np.float64)
        neg = np.add.reduceat(w * (1 - y_ord), tie_starts).astype(np.float64)
        tot_p = pos.sum()
        tot_n = neg.sum()
        if tot_p == 0.0 or tot_n == 0.0:
            return None, None
        # AUROC (exact Mann-Whitney U with 0.5 tie credit)
        u = float(pos @ (np.cumsum(neg) - 0.5 * neg))
        auroc = u / (tot_p * tot_n)
        # AP (exact sklearn step-wise precision-recall area, descending score order)
        pos_rev = pos[::-1]
        neg_rev = neg[::-1]
        tp_cum = np.cumsum(pos_rev)
        fp_cum = np.cumsum(neg_rev)
        prec = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)
        ap = float(np.sum(prec * pos_rev) / tot_p)
        return auroc, ap

    ones = np.ones(n_cases, dtype=np.int64)
    pt_auroc, pt_ap = {}, {}
    for m in methods:
        pt_auroc[m], pt_ap[m] = fast_auroc_ap_from_plan(plans[m], ones)

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws_auroc = {m: [] for m in methods}
    draws_ap = {m: [] for m in methods}
    draws_da = {m: [] for m in methods if m != baseline_key}
    draws_dap = {m: [] for m in methods if m != baseline_key}

    for _ in range(BOOTSTRAP_DRAWS):
        mult = np.bincount(rng.integers(n_cases, size=n_cases), minlength=n_cases)
        res_b = {m: fast_auroc_ap_from_plan(plans[m], mult) for m in methods}
        if res_b[baseline_key][0] is None:
            continue
        ba, bap = res_b[baseline_key]
        for m in methods:
            ma, map_ = res_b[m]
            draws_auroc[m].append(ma)
            draws_ap[m].append(map_)
            if m != baseline_key:
                draws_da[m].append(ma - ba)
                draws_dap[m].append(map_ - bap)

    def summarize(pt, arr):
        if pt is None or not arr:
            return {'point': pt, 'ci95_lo': None, 'ci95_hi': None, 'n_valid': 0}
        lo, hi = np.quantile(arr, (0.025, 0.975))
        return {'point': float(pt), 'ci95_lo': float(lo), 'ci95_hi': float(hi), 'n_valid': len(arr)}

    def two_sided_p(arr):
        if not arr:
            return None
        a = np.asarray(arr, dtype=np.float64)
        p_le = float(np.mean(a <= 0.0))
        p_ge = float(np.mean(a >= 0.0))
        return float(min(1.0, 2.0 * min(p_le, p_ge)))

    out = {}
    for m in methods:
        entry = {
            'auroc': summarize(pt_auroc[m], draws_auroc[m]),
            'ap': summarize(pt_ap[m], draws_ap[m]),
        }
        if m != baseline_key:
            d_a_pt = None if (pt_auroc[m] is None or pt_auroc[baseline_key] is None) else (pt_auroc[m] - pt_auroc[baseline_key])
            d_ap_pt = None if (pt_ap[m] is None or pt_ap[baseline_key] is None) else (pt_ap[m] - pt_ap[baseline_key])
            entry['delta_auroc'] = {**summarize(d_a_pt, draws_da[m]), 'p_value': two_sided_p(draws_da[m])}
            entry['delta_ap'] = {**summarize(d_ap_pt, draws_dap[m]), 'p_value': two_sided_p(draws_dap[m])}
        out[m] = entry
    return out


def eval_threshold(probs: np.ndarray, y: np.ndarray, thresh: float, prep_mask: np.ndarray | None = None) -> dict:
    pred = (probs >= thresh).astype(np.int64)
    y = y.astype(np.int64)
    tp = int(((pred == 1) & (y == 1)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    sens = tp / (tp + fn) if (tp + fn) > 0 else float('nan')
    spec = tn / (tn + fp) if (tn + fp) > 0 else float('nan')
    ppv = tp / (tp + fp) if (tp + fp) > 0 else float('nan')
    fpr = fp / (tn + fp) if (tn + fp) > 0 else float('nan')
    prep_fpr = None
    if prep_mask is not None and prep_mask.any():
        pm = prep_mask & (y == 0)
        if pm.any():
            prep_fpr = float((pred[pm] == 1).mean())
    return {
        'threshold': float(thresh),
        'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn,
        'sensitivity': float(sens),
        'specificity': float(spec),
        'ppv': float(ppv),
        'fpr': float(fpr),
        'prep_phase_fpr': prep_fpr,
    }


def make_fig5(disc_df: pd.DataFrame, conv_sages_df: pd.DataFrame, direct_viol_df: pd.DataFrame, out_dir: Path):
    plt.rcParams['font.sans-serif'] = ['Arial', 'SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2), dpi=300)

    # --- Panel a: Complete CVS AP across 3 test cohorts x primary architectures ---
    ax = axes[0]
    cohorts = ['SAGES_test', 'Endoscapes2023', 'Cholec80-CVS']
    plot_models = [
        ('SAGES_test', 'DINOv2_Large_336', 'SAGES\nDINOv2'),
        ('SAGES_test', 'ConvNeXt_Base', 'SAGES\nConvNeXt'),
        ('SAGES_test', 'EndoViT_Standard', 'SAGES\nEndoViT'),
        ('Endoscapes2023', 'DINOv2_Large_336', 'Endo\nDINOv2'),
        ('Endoscapes2023', 'ConvNeXt_Base', 'Endo\nConvNeXt'),
        ('Endoscapes2023', 'EndoViT_Standard', 'Endo\nEndoViT'),
        ('Cholec80-CVS', 'DINOv2_Large_336', 'Cholec80\nDINOv2'),
        ('Cholec80-CVS', 'ConvNeXt_Base', 'Cholec80\nConvNeXt'),
    ]
    methods_a = ['Direct', 'Prod', 'Min', 'Affine+Prod']
    colors_a = ['#6c757d', '#2b5c8f', '#3d9970', '#e07a5f']
    x = np.arange(len(plot_models))
    w = 0.20

    panel_a_rows = []
    for mi, mname in enumerate(methods_a):
        pts, lo_e, hi_e = [], [], []
        for coh, mod, lbl in plot_models:
            sub = disc_df[(disc_df['cohort'] == coh) & (disc_df['model'] == mod) & (disc_df['method'] == mname)]
            r = sub.iloc[0]
            pt = float(r['ap'])
            lo = float(r['ap_ci95_lo'])
            hi = float(r['ap_ci95_hi'])
            pts.append(pt)
            lo_e.append(max(0.0, pt - lo))
            hi_e.append(max(0.0, hi - pt))
            panel_a_rows.append({'cohort': coh, 'model': mod, 'method': mname, 'ap': pt, 'ci95_lo': lo, 'ci95_hi': hi})
        ax.bar(x + (mi - 1.5) * w, pts, w, yerr=[lo_e, hi_e], capsize=2, label=mname, color=colors_a[mi], edgecolor='white', lw=0.4)

    pd.DataFrame(panel_a_rows).to_csv(out_dir / 'fig5_source_data_panel_a.csv', index=False)
    ax.set_xticks(x)
    ax.set_xticklabels([t[2] for t in plot_models], fontsize=8)
    ax.set_ylabel('Complete CVS AP (PR-AUC, 95% CI)', fontsize=9.5)
    ax.set_title('a  Complete CVS AP Across Three Test Cohorts', fontsize=10.5, fontweight='bold', loc='left')
    ax.legend(frameon=False, fontsize=8, ncol=2, loc='upper right')
    ax.grid(axis='y', alpha=0.25)
    ax.set_ylim(0.0, 1.0)

    # --- Panel b: ConvNeXt-Base SAGES test Complete CVS positive frames histogram ---
    ax = axes[1]
    pos = conv_sages_df[conv_sages_df['y_cvs'] == 1].copy()
    pos[['case_id', 'frame_id', 'p_Direct', 'p_Prod', 'p_Min']].to_csv(out_dir / 'fig5_source_data_panel_b.csv', index=False)
    bins = np.linspace(0.0, 1.0, 26)
    ax.hist(pos['p_Direct'], bins=bins, alpha=0.48, color='#6c757d', label=f"Direct (med={pos['p_Direct'].median():.3f})", edgecolor='black', lw=0.3)
    ax.hist(pos['p_Prod'], bins=bins, alpha=0.48, color='#2b5c8f', label=f"Prod (med={pos['p_Prod'].median():.3f})", edgecolor='black', lw=0.3)
    ax.hist(pos['p_Min'], bins=bins, alpha=0.48, color='#3d9970', label=f"Min (med={pos['p_Min'].median():.3f})", edgecolor='black', lw=0.3)
    ax.axvline(pos['p_Direct'].median(), color='#495057', ls='--', lw=1.3)
    ax.axvline(pos['p_Prod'].median(), color='#1d3f63', ls='--', lw=1.3)
    ax.axvline(pos['p_Min'].median(), color='#236b4a', ls='--', lw=1.3)
    ax.set_xlabel('Predicted Complete CVS Probability (y_cvs = 1)', fontsize=9.5)
    ax.set_ylabel('True Positive Frame Count (SAGES test)', fontsize=9.5)
    ax.set_title(f'b  ConvNeXt-Base Tail Collapse Rescue (n={len(pos)})', fontsize=10.5, fontweight='bold', loc='left')
    ax.legend(frameon=False, fontsize=8.5, loc='upper right')
    ax.grid(axis='y', alpha=0.25)

    # --- Panel c: Direct Head Fréchet Violation Scatter ---
    ax = axes[2]
    direct_viol_df[['case_id', 'frame_id', 'min_p123', 'p_Direct', 'y_cvs']].to_csv(out_dir / 'fig5_source_data_panel_c.csv', index=False)
    xs = direct_viol_df['min_p123'].to_numpy()
    ys = direct_viol_df['p_Direct'].to_numpy()
    viol_01 = (ys > xs + 0.01)
    viol_05 = (ys > xs + 0.05)

    diag = np.linspace(0.0, 1.0, 100)
    ax.fill_between(diag, diag, 1.0, color='#f8d7da', alpha=0.55, label='Fréchet Violation Zone (p_direct > min)')
    ax.plot(diag, diag, 'r--', lw=1.2)
    ax.scatter(xs[~viol_01], ys[~viol_01], s=7, alpha=0.35, color='#2b5c8f', edgecolors='none', label='Valid (≤ min + 0.01)')
    ax.scatter(xs[viol_01], ys[viol_01], s=12, alpha=0.75, color='#c0392b', edgecolors='none',
               label=f'Violations >0.01: {viol_01.mean()*100:.2f}% (n={viol_01.sum()})')
    ax.text(0.04, 0.88, f'Fréchet Violation Zone\n>0.01: {viol_01.mean()*100:.2f}%\n>0.05: {viol_05.mean()*100:.2f}%\nMax: {max(0.0, float((ys - xs).max())):.3f}',
            fontsize=8.2, color='#8b0000', bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='#c0392b', alpha=0.85))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel('min(p_C1, p_C2, p_C3)', fontsize=9.5)
    ax.set_ylabel('Direct Head p_complete_cvs', fontsize=9.5)
    ax.set_title('c  Direct Head Fréchet Axiom Violations (DINOv2 SAGES)', fontsize=10.5, fontweight='bold', loc='left')
    ax.legend(frameon=False, fontsize=7.8, loc='lower right')
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_dir / 'fig5_compositional_conjunction.png', dpi=300)
    fig.savefig(out_dir / 'fig5_compositional_conjunction.pdf')
    plt.close(fig)


def main():
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load frozen 05_freeze calibration JSONs (for exact frozen complete_cvs_temperature)
    cal_336 = json.loads((ROOT / 'gemini_audit_bundle/05_freeze_primary_a10_336/frozen_calibration_and_fusion.json').read_text(encoding='utf-8'))
    cal_518 = json.loads((ROOT / 'gemini_audit_bundle/05_freeze_sensitivity_amd_518/frozen_calibration_and_fusion.json').read_text(encoding='utf-8'))

    # Load ground-truth timelines
    sages_train_tl = pd.read_csv(ROOT / 'gemini_supplement_flat/sages_train_manifest.csv', dtype={'case_id': str, 'video_name': str})
    if 'video_name' not in sages_train_tl.columns:
        sages_train_tl['video_name'] = sages_train_tl['case_id']
    sages_train_tl['case_id'] = sages_train_tl['video_name'].astype(str)

    sages_test_tl = pd.read_csv(ROOT / 'final_results/06_predictions/primary_osf_locked/sages_test_timeline.csv', dtype={'case_id': str, 'video_name': str})
    endo_test_tl = pd.read_csv(ROOT / 'final_results/06_predictions/primary_osf_locked/endoscapes_test_timeline.csv', dtype={'case_id': str, 'video_name': str})
    cholec_tl = pd.read_csv(Path(r'D:\cholec80_cvs_prep\cholec80_cvs_manifest.csv'), dtype={'case_id': str, 'video_name': str})
    cholec_tl['c1'] = (cholec_tl['c1_ordinal'] == 2).astype(int)
    cholec_tl['c2'] = (cholec_tl['c2_ordinal'] == 2).astype(int)
    cholec_tl['c3'] = (cholec_tl['c3_ordinal'] == 2).astype(int)
    cholec_tl['complete_cvs'] = ((cholec_tl['c1_ordinal'] == 2) & (cholec_tl['c2_ordinal'] == 2) & (cholec_tl['c3_ordinal'] == 2)).astype(int)

    # Map all 6 models -> exact OOF & test prediction files + frozen complete_cvs temperature
    a10_tr = ROOT / 'a10_results_verified/CVS_Audit_v2/04_training'
    p1 = ROOT / 'final_results/06_predictions/primary_osf_locked'
    p2 = ROOT / 'final_results/06_predictions/sensitivity_amd_518'
    p10 = ROOT / 'final_results/06_predictions/cholec80_row10'

    model_specs = {
        'EndoViT_Standard': {
            'oof': next((a10_tr / 'visual_5fold/EndoViT/512').glob('*/oof_logits.csv')),
            'SAGES_test': p1 / 'sages_test_EndoViT_Standard_logits.csv',
            'Endoscapes2023': p1 / 'endoscapes_test_EndoViT_Standard_logits.csv',
            'Cholec80-CVS': None,
            't_full': float(cal_336['models']['EndoViT_Standard']['complete_cvs_temperature']),
        },
        'EndoViT_IPW': {
            'oof': next((a10_tr / 'visual_5fold_debias/EndoViT/512').glob('*/oof_logits.csv')),
            'SAGES_test': p1 / 'sages_test_EndoViT_IPW_logits.csv',
            'Endoscapes2023': p1 / 'endoscapes_test_EndoViT_IPW_logits.csv',
            'Cholec80-CVS': None,
            't_full': float(cal_336['models']['EndoViT_IPW']['complete_cvs_temperature']),
        },
        'EndoViT_GlobalWeight': {
            'oof': next((a10_tr / 'visual_5fold_global_weight/EndoViT/512').glob('*/oof_logits.csv')),
            'SAGES_test': p1 / 'sages_test_EndoViT_GlobalWeight_logits.csv',
            'Endoscapes2023': p1 / 'endoscapes_test_EndoViT_GlobalWeight_logits.csv',
            'Cholec80-CVS': None,
            't_full': float(cal_336['models']['EndoViT_GlobalWeight']['complete_cvs_temperature']),
        },
        'ConvNeXt_Base': {
            'oof': OOF_CACHE / 'ConvNeXt_Base_oof_logits.csv',
            'SAGES_test': p1 / 'sages_test_ConvNeXt_Base_logits.csv',
            'Endoscapes2023': p1 / 'endoscapes_test_ConvNeXt_Base_logits.csv',
            'Cholec80-CVS': p10 / 'cholec80_ConvNeXt_Base_384_logits.csv',
            't_full': float(cal_336['models']['ConvNeXt_Base']['complete_cvs_temperature']),
        },
        'DINOv2_Large_336': {
            'oof': OOF_CACHE / 'DINOv2_Large_336_oof_logits.csv',
            'SAGES_test': p1 / 'sages_test_DINOv2_Large_logits.csv',
            'Endoscapes2023': p1 / 'endoscapes_test_DINOv2_Large_logits.csv',
            'Cholec80-CVS': p10 / 'cholec80_DINOv2_Large_336_logits.csv',
            't_full': float(cal_336['models']['DINOv2_Large']['complete_cvs_temperature']),
        },
        'DINOv2_Large_518': {
            'oof': OOF_CACHE / 'DINOv2_Large_518_oof_logits.csv',
            'SAGES_test': p2 / 'sages_test_DINOv2_Large_logits.csv',
            'Endoscapes2023': p2 / 'endoscapes_test_DINOv2_Large_logits.csv',
            'Cholec80-CVS': None,
            't_full': float(cal_518['models']['DINOv2_Large']['complete_cvs_temperature']),
        },
    }

    input_hashes = {
        'sages_train_manifest.csv': sha256_file(ROOT / 'gemini_supplement_flat/sages_train_manifest.csv'),
        'sages_test_timeline.csv': sha256_file(ROOT / 'final_results/06_predictions/primary_osf_locked/sages_test_timeline.csv'),
        'endoscapes_test_timeline.csv': sha256_file(ROOT / 'final_results/06_predictions/primary_osf_locked/endoscapes_test_timeline.csv'),
        'cholec80_cvs_manifest.csv': sha256_file(Path(r'D:\cholec80_cvs_prep\cholec80_cvs_manifest.csv')),
    }

    disc_rows = []
    viol_rows = []
    tail_rows = []
    thr_rows = []
    locked_params = {}

    conv_sages_for_fig = None
    dino_sages_for_fig = None

    methods = ('Direct', 'Prod', 'Min', 'Affine+Prod', 'Affine+Min')

    for mname, spec in model_specs.items():
        print(f'\n=== Processing {mname} ===', flush=True)
        oof_path = spec['oof']
        assert oof_path.is_file(), f'Missing OOF file: {oof_path}'
        input_hashes[f'{mname}_oof'] = sha256_file(oof_path)

        oof_df = pd.read_csv(oof_path, dtype={'video_name': str, 'case_id': str}, float_precision='round_trip')
        if 'case_id' not in oof_df.columns:
            oof_df['case_id'] = oof_df['video_name'].astype(str)
        oof_m = sages_train_tl[['case_id', 'frame_id', 'fold', 'c1', 'c2', 'c3', 'complete_cvs']].merge(
            oof_df[['case_id', 'frame_id', 'c1_logit', 'c2_logit', 'c3_logit', 'complete_cvs_logit']],
            on=['case_id', 'frame_id'], how='inner', validate='one_to_one',
        )
        assert len(oof_m) == 12600

        # 1. Fit full-OOF affine params (locked for test sets) AND 5-fold cross-fitted affine probs (for leak-free OOF thresholds!)
        full_affine = {}
        oof_aff_probs = {}
        for k in ('c1', 'c2', 'c3'):
            z_all = oof_m[f'{k}_logit'].to_numpy(dtype=np.float64)
            y_all = oof_m[k].to_numpy(dtype=np.int64)
            a_full, b_full = fit_affine_1d(z_all, y_all)
            full_affine[k] = {'a': a_full, 'b': b_full}

            # 5-fold cross-fitting on OOF to avoid in-fold leakage when locking thresholds
            p_cf = np.empty(len(oof_m), dtype=np.float64)
            folds = oof_m['fold'].to_numpy(dtype=np.int64)
            for f in range(5):
                tr = folds != f
                va = folds == f
                af, bf = fit_affine_1d(z_all[tr], y_all[tr])
                p_cf[va] = sigmoid(af * z_all[va] + bf)
            oof_aff_probs[k] = p_cf

        p1_oof = sigmoid(oof_m['c1_logit'].to_numpy())
        p2_oof = sigmoid(oof_m['c2_logit'].to_numpy())
        p3_oof = sigmoid(oof_m['c3_logit'].to_numpy())
        oof_scores = {
            'Direct': sigmoid(oof_m['complete_cvs_logit'].to_numpy() / spec['t_full']),
            'Prod': p1_oof * p2_oof * p3_oof,
            'Min': np.minimum(np.minimum(p1_oof, p2_oof), p3_oof),
            'Affine+Prod': oof_aff_probs['c1'] * oof_aff_probs['c2'] * oof_aff_probs['c3'],
            'Affine+Min': np.minimum(np.minimum(oof_aff_probs['c1'], oof_aff_probs['c2']), oof_aff_probs['c3']),
        }
        y_oof_cvs = oof_m['complete_cvs'].to_numpy(dtype=np.int64)
        model_thresholds = {meth: lock_thresholds(oof_scores[meth], y_oof_cvs) for meth in methods}
        locked_params[mname] = {
            'frozen_complete_cvs_temperature': spec['t_full'],
            'affine_params_full_oof': full_affine,
            'locked_thresholds_sages_oof': model_thresholds,
        }

        # 2. Evaluate across all available test cohorts (zero tuning!)
        cohort_defs = [
            ('SAGES_test', spec['SAGES_test'], sages_test_tl, ['case_id', 'frame_id']),
            ('Endoscapes2023', spec['Endoscapes2023'], endo_test_tl, ['case_id', 'frame_id']),
            ('Cholec80-CVS', spec['Cholec80-CVS'], cholec_tl, ['case_id', 'frame_id']),
        ]
        for coh_name, pred_path, tl_df, join_keys in cohort_defs:
            if pred_path is None:
                continue
            input_hashes[f'{mname}_{coh_name}'] = sha256_file(pred_path)
            pr = pd.read_csv(pred_path, dtype={'case_id': str, 'video_name': str}, float_precision='round_trip')
            if 'case_id' not in pr.columns:
                pr['case_id'] = pr['video_name'].astype(str)
            cols_need = list(join_keys) + ['c1_logit', 'c2_logit', 'c3_logit', 'complete_cvs_logit']
            if 'complete_cvs_prob_cal' in pr.columns:
                cols_need.append('complete_cvs_prob_cal')
            tl_cols = list(join_keys) + ['c1', 'c2', 'c3', 'complete_cvs'] + (['phase'] if 'phase' in tl_df.columns else [])
            df = tl_df[tl_cols].merge(pr[cols_need], on=join_keys, how='inner', validate='one_to_one')
            assert len(df) == len(tl_df)

            z1 = df['c1_logit'].to_numpy(dtype=np.float64)
            z2 = df['c2_logit'].to_numpy(dtype=np.float64)
            z3 = df['c3_logit'].to_numpy(dtype=np.float64)
            z4 = df['complete_cvs_logit'].to_numpy(dtype=np.float64)
            y_cvs = df['complete_cvs'].to_numpy(dtype=np.int64)
            cases = df['case_id'].to_numpy(dtype=str)
            prep_mask = (df['phase'].to_numpy() == 'Preparation') if 'phase' in df.columns else None

            p1 = sigmoid(z1)
            p2 = sigmoid(z2)
            p3 = sigmoid(z3)
            p_min_raw = np.minimum(np.minimum(p1, p2), p3)

            p1_a = sigmoid(full_affine['c1']['a'] * z1 + full_affine['c1']['b'])
            p2_a = sigmoid(full_affine['c2']['a'] * z2 + full_affine['c2']['b'])
            p3_a = sigmoid(full_affine['c3']['a'] * z3 + full_affine['c3']['b'])
            p_min_aff = np.minimum(np.minimum(p1_a, p2_a), p3_a)

            p_direct = df['complete_cvs_prob_cal'].to_numpy(dtype=np.float64) if 'complete_cvs_prob_cal' in df.columns else sigmoid(z4 / spec['t_full'])
            scores = {
                'Direct': p_direct,
                'Prod': p1 * p2 * p3,
                'Min': p_min_raw,
                'Affine+Prod': p1_a * p2_a * p3_a,
                'Affine+Min': p_min_aff,
            }

            # Save slices for Fig. 5
            if mname == 'ConvNeXt_Base' and coh_name == 'SAGES_test':
                conv_sages_for_fig = pd.DataFrame({
                    'case_id': cases, 'frame_id': df['frame_id'].to_numpy(), 'y_cvs': y_cvs,
                    'p_Direct': scores['Direct'], 'p_Prod': scores['Prod'], 'p_Min': scores['Min'],
                })
            if mname == 'DINOv2_Large_336' and coh_name == 'SAGES_test':
                dino_sages_for_fig = pd.DataFrame({
                    'case_id': cases, 'frame_id': df['frame_id'].to_numpy(), 'y_cvs': y_cvs,
                    'min_p123': p_min_raw, 'p_Direct': scores['Direct'],
                })

            # Dim 1: Paired case-level bootstrap
            boot = paired_case_bootstrap(cases, y_cvs, scores, baseline_key='Direct')
            for meth in methods:
                bm = boot[meth]
                row = {
                    'cohort': coh_name, 'model': mname, 'method': meth,
                    'cases': int(len(np.unique(cases))), 'frames': len(df), 'pos_frames': int(y_cvs.sum()),
                    'auroc': bm['auroc']['point'], 'auroc_ci95_lo': bm['auroc']['ci95_lo'], 'auroc_ci95_hi': bm['auroc']['ci95_hi'],
                    'ap': bm['ap']['point'], 'ap_ci95_lo': bm['ap']['ci95_lo'], 'ap_ci95_hi': bm['ap']['ci95_hi'],
                    'delta_auroc': bm['delta_auroc']['point'] if meth != 'Direct' else 0.0,
                    'delta_auroc_ci95_lo': bm['delta_auroc']['ci95_lo'] if meth != 'Direct' else None,
                    'delta_auroc_ci95_hi': bm['delta_auroc']['ci95_hi'] if meth != 'Direct' else None,
                    'delta_auroc_p': bm['delta_auroc']['p_value'] if meth != 'Direct' else None,
                    'delta_ap': bm['delta_ap']['point'] if meth != 'Direct' else 0.0,
                    'delta_ap_ci95_lo': bm['delta_ap']['ci95_lo'] if meth != 'Direct' else None,
                    'delta_ap_ci95_hi': bm['delta_ap']['ci95_hi'] if meth != 'Direct' else None,
                    'delta_ap_p': bm['delta_ap']['p_value'] if meth != 'Direct' else None,
                }
                disc_rows.append(row)

            # Dim 2: Fréchet probability axiom violations
            for meth in methods:
                p_m = scores[meth]
                ref_min = p_min_aff if meth.startswith('Affine') else p_min_raw
                diff = p_m - ref_min
                v01 = int((diff > 0.01).sum())
                v05 = int((diff > 0.05).sum())
                if meth != 'Direct':
                    assert v01 == 0 and v05 == 0, f'Conjunction {meth} violated Fréchet bound!'
                viol_rows.append({
                    'cohort': coh_name, 'model': mname, 'method': meth,
                    'frames': len(df),
                    'viol_gt_0p01_count': v01, 'viol_gt_0p01_pct': 100.0 * v01 / len(df),
                    'viol_gt_0p05_count': v05, 'viol_gt_0p05_pct': 100.0 * v05 / len(df),
                    'max_violation_magnitude': max(0.0, float(diff.max())),
                })

            # Dim 3: Tail collapse & calibration
            pos_mask = y_cvs == 1
            for meth in methods:
                p_m = scores[meth]
                p_pos = p_m[pos_mask]
                tail_rows.append({
                    'cohort': coh_name, 'model': mname, 'method': meth,
                    'pos_frames': int(pos_mask.sum()),
                    'pos_p10': float(np.quantile(p_pos, 0.10)),
                    'pos_p25': float(np.quantile(p_pos, 0.25)),
                    'pos_median': float(np.median(p_pos)),
                    'pos_mean': float(np.mean(p_pos)),
                    'ece_15bin': ece_15bin(p_m, y_cvs, 15),
                    'brier': brier_score(p_m, y_cvs),
                })

            # Dim 4: Frozen threshold transfer (spec90 & spec95)
            for meth in methods:
                for tname in ('spec90', 'spec95'):
                    th = model_thresholds[meth][tname]
                    ev = eval_threshold(scores[meth], y_cvs, th, prep_mask=prep_mask)
                    thr_rows.append({
                        'cohort': coh_name, 'model': mname, 'method': meth, 'operating_point': tname,
                        **ev,
                    })

            print(f'  {coh_name:15s} done (Direct AP={boot["Direct"]["ap"]["point"]:.4f} | Prod AP={boot["Prod"]["ap"]["point"]:.4f} | Min AP={boot["Min"]["ap"]["point"]:.4f} | Aff+Prod AP={boot["Affine+Prod"]["ap"]["point"]:.4f})', flush=True)

    # Save 4 CSV tables
    disc_df = pd.DataFrame(disc_rows)
    viol_df = pd.DataFrame(viol_rows)
    tail_df = pd.DataFrame(tail_rows)
    thr_df = pd.DataFrame(thr_rows)

    f_disc = OUT_DIR / 'table_conjunction_discrimination_bootstrap.csv'
    f_viol = OUT_DIR / 'table_frechet_violation.csv'
    f_tail = OUT_DIR / 'table_tail_collapse_and_calibration.csv'
    f_thr = OUT_DIR / 'table_frozen_threshold_transfer.csv'
    disc_df.to_csv(f_disc, index=False, encoding='utf-8')
    viol_df.to_csv(f_viol, index=False, encoding='utf-8')
    tail_df.to_csv(f_tail, index=False, encoding='utf-8')
    thr_df.to_csv(f_thr, index=False, encoding='utf-8')

    # Generate Fig. 5
    make_fig5(disc_df, conv_sages_for_fig, dino_sages_for_fig, OUT_DIR)

    # Write audit manifest JSON
    elapsed = time.perf_counter() - t0
    out_files = [
        f_disc, f_viol, f_tail, f_thr,
        OUT_DIR / 'fig5_compositional_conjunction.png',
        OUT_DIR / 'fig5_compositional_conjunction.pdf',
        OUT_DIR / 'fig5_source_data_panel_a.csv',
        OUT_DIR / 'fig5_source_data_panel_b.csv',
        OUT_DIR / 'fig5_source_data_panel_c.csv',
    ]
    manifest = {
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'compute_device': 'CPU_ONLY',
        'bootstrap_draws': BOOTSTRAP_DRAWS,
        'bootstrap_seed': BOOTSTRAP_SEED,
        'elapsed_seconds': round(elapsed, 2),
        'input_sha256': input_hashes,
        'output_sha256': {p.name: sha256_file(p) for p in out_files if p.is_file()},
        'locked_parameters': locked_params,
    }
    (OUT_DIR / 'audit_manifest_method2.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'\n=== METHOD 2 PURE-CPU AUDIT COMPLETE IN {elapsed:.1f}s ===', flush=True)


if __name__ == '__main__':
    main()
