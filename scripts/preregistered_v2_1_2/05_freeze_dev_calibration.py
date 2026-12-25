"""Stage 4: Freeze all Stage 2/3 development weights, fit nested H1 fusion,
temperature scaling, and 90% specificity thresholds on SAGES dev OOF only.

Strictly zero access to SAGES test/ or any external cohort. Generates:
  - 05_freeze/frozen_calibration_and_fusion.json
  - 05_freeze/frozen_weights_manifest_sha256.json
  - 05_freeze/osf_registration_update_ready_to_paste.md
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT = Path('/content/drive/MyDrive/CVS_Audit_v2')
BENCH_DIR = PROJECT / '03_benchmarks'
TRAIN_DIR = PROJECT / '04_training'
FREEZE_DIR = PROJECT / '05_freeze'
TIME_OOF = PROJECT / '02_preprocessing/pre_gpu_audit/seed42_dev/06_predictions/sages_train_time_only_oof.csv'
TIME_OOF_SHA = 'e70c86a2199f088ae3c44cfbf7f638f8a283256fed8396a239d504f99cc372ac'
KNOTS = (5.0, 35.0, 60.0, 90.0)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def rcs_basis(t: np.ndarray, knots=KNOTS) -> np.ndarray:
    """4-knot restricted cubic spline basis (3 columns: t, s1, s2)."""
    t = np.asarray(t, dtype=np.float64)
    k1, k2, k3, k4 = knots
    denom = (k4 - k1) ** 2

    def pos_cube(x):
        return np.maximum(x, 0.0) ** 3

    s1 = (pos_cube(t - k1) - pos_cube(t - k3) * (k4 - k1) / (k4 - k3)
          + pos_cube(t - k4) * (k3 - k1) / (k4 - k3)) / denom
    s2 = (pos_cube(t - k2) - pos_cube(t - k3) * (k4 - k2) / (k4 - k3)
          + pos_cube(t - k4) * (k3 - k2) / (k4 - k3)) / denom
    return np.column_stack([t, s1, s2])


def fit_logistic_newton(X: np.ndarray, y: np.ndarray, l2: float = 1e-8, max_iter: int = 100) -> np.ndarray:
    """Unregularized (tiny ridge for numerical stability) MLE logistic regression via IRLS."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    Xd = np.column_stack([np.ones(len(X)), X])
    beta = np.zeros(Xd.shape[1], dtype=np.float64)
    reg = np.eye(Xd.shape[1]) * l2
    reg[0, 0] = 0.0
    for _ in range(max_iter):
        eta = np.clip(Xd @ beta, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        w = np.maximum(p * (1.0 - p), 1e-12)
        grad = Xd.T @ (p - y) + reg @ beta
        hess = (Xd.T * w) @ Xd + reg
        step = np.linalg.solve(hess, grad)
        beta -= step
        if np.max(np.abs(step)) < 1e-10:
            break
    return beta


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """1D scalar temperature T > 0 minimizing binary cross-entropy on dev OOF."""
    logits = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    def nll(log_t):
        T = math.exp(log_t)
        z = np.clip(logits / T, -40.0, 40.0)
        return float(np.mean(np.logaddexp(0.0, z) - y * z))

    # Golden-section search on log(T) in [-3, 3] (T in [0.05, 20.0])
    lo, hi = -3.0, 3.0
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    c = hi - phi * (hi - lo)
    d = lo + phi * (hi - lo)
    fc, fd = nll(c), nll(d)
    for _ in range(80):
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - phi * (hi - lo)
            fc = nll(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + phi * (hi - lo)
            fd = nll(d)
    return float(math.exp(0.5 * (lo + hi)))


def specificity_threshold(probs: np.ndarray, y: np.ndarray, target_spec: float) -> float:
    """Smallest threshold achieving empirical specificity >= target_spec on dev OOF negatives."""
    neg = np.sort(probs[y == 0])
    if len(neg) == 0:
        raise ValueError('No negative samples for specificity threshold')
    idx = min(len(neg) - 1, int(math.ceil(target_spec * len(neg))) - 1)
    return float(neg[max(0, idx)])


def youden_threshold(probs: np.ndarray, y: np.ndarray) -> float:
    order = np.argsort(-probs)
    p_s = probs[order]
    y_s = y[order]
    tp = np.cumsum(y_s == 1)
    fp = np.cumsum(y_s == 0)
    tpr = tp / max(1, int((y == 1).sum()))
    fpr = fp / max(1, int((y == 0).sum()))
    j = tpr - fpr
    best = int(np.argmax(j))
    return float(p_s[best])


def find_latest_oof(parent: Path, model: str, resolution: int) -> Path:
    base = parent / model / str(resolution)
    if not base.is_dir():
        raise FileNotFoundError(f'Missing trained model dir: {base}')
    matches = sorted(base.glob('*/oof_complete.json'), key=lambda p: p.stat().st_mtime, reverse=True)
    if not matches:
        raise FileNotFoundError(f'No oof_complete.json under {base}')
    return matches[0].parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=PROJECT)
    args = parser.parse_args()
    project = args.project
    bench_dir = project / '03_benchmarks'
    train_dir = project / '04_training'
    freeze_dir = project / '05_freeze'
    freeze_dir.mkdir(parents=True, exist_ok=True)

    sel = json.loads((bench_dir / 'stage1_selected_resolutions.json').read_text(encoding='utf-8'))
    res = sel['selected_resolutions']

    time_oof_path = project / '02_preprocessing/pre_gpu_audit/seed42_dev/06_predictions/sages_train_time_only_oof.csv'
    assert sha256_file(time_oof_path) == TIME_OOF_SHA, 'Locked Time-only OOF SHA mismatch'
    time_df = pd.read_csv(time_oof_path, dtype={'case_id': str}, float_precision='round_trip')
    time_df = time_df.rename(columns={'case_id': 'video_name'})

    # Also load full dev manifest for complete_cvs target
    manifest_path = project / '01_data_manifest/sages_train_manifest.csv'
    man_df = pd.read_csv(manifest_path, dtype={'video_name': str})
    dev_df = time_df[['video_name', 'frame_id', 'seconds_before_first_clip', 'c1']].merge(
        man_df[['video_name', 'frame_id', 'c2', 'c3', 'complete_cvs']],
        on=['video_name', 'frame_id'], how='inner', validate='one_to_one',
    ).sort_values(['video_name', 'frame_id']).reset_index(drop=True)
    assert len(dev_df) == 12600

    arms = {
        'EndoViT_Standard': find_latest_oof(train_dir / 'visual_5fold', 'EndoViT', res['EndoViT']),
        'EndoViT_IPW': find_latest_oof(train_dir / 'visual_5fold_debias', 'EndoViT', res['EndoViT']),
        'EndoViT_GlobalWeight': find_latest_oof(train_dir / 'visual_5fold_global_weight', 'EndoViT', res['EndoViT']),
        'ConvNeXt_Base': find_latest_oof(train_dir / 'visual_5fold', 'ConvNeXt-Base', res['ConvNeXt-Base']),
        'DINOv2_Large': find_latest_oof(train_dir / 'visual_5fold', 'DINOv2-Large', res['DINOv2-Large']),
    }

    t_vals = dev_df['seconds_before_first_clip'].to_numpy(dtype=np.float64)
    y_c1 = dev_df['c1'].to_numpy(dtype=np.int64)
    y_full = dev_df['complete_cvs'].to_numpy(dtype=np.int64)
    X_rcs = rcs_basis(t_vals)
    beta_time_rcs = fit_logistic_newton(X_rcs, y_c1)

    # 18-bin saturated time-only log-odds
    bins_18 = {}
    for sec in range(5, 91, 5):
        sub = y_c1[t_vals == sec]
        p = np.clip(sub.mean(), 1e-6, 1.0 - 1e-6)
        bins_18[str(sec)] = float(math.log(p / (1.0 - p)))

    calibration = {
        'frozen_utc': datetime.now(timezone.utc).isoformat(),
        'selected_resolutions': res,
        'time_only_rcs': {
            'knots': list(KNOTS),
            'beta_intercept_t_s1_s2': beta_time_rcs.tolist(),
        },
        'time_only_18bin_log_odds': bins_18,
        'models': {},
    }
    weights_manifest = {'frozen_utc': calibration['frozen_utc'], 'visual_arms': {}, 'h3_mstcn': {}}

    for arm_name, arm_dir in arms.items():
        oof_receipt = json.loads((arm_dir / 'oof_complete.json').read_text(encoding='utf-8'))
        oof_path = arm_dir / 'oof_logits.csv'
        assert sha256_file(oof_path) == oof_receipt['sha256'], f'OOF SHA mismatch for {arm_name}'
        oof = pd.read_csv(oof_path, dtype={'video_name': str}, float_precision='round_trip')
        merged = dev_df.merge(oof, on=['video_name', 'frame_id'], how='inner', validate='one_to_one')
        assert len(merged) == 12600

        z_c1 = merged['c1_logit'].to_numpy(dtype=np.float64)
        z_full = merged['complete_cvs_logit'].to_numpy(dtype=np.float64)
        t_c1 = fit_temperature(z_c1, y_c1)
        t_full = fit_temperature(z_full, y_full)
        p_c1 = 1.0 / (1.0 + np.exp(-np.clip(z_c1 / t_c1, -40.0, 40.0)))
        p_full = 1.0 / (1.0 + np.exp(-np.clip(z_full / t_full, -40.0, 40.0)))

        # Nested Image + Time fusion (RCS)
        X_comb = np.column_stack([z_c1, X_rcs])
        beta_comb = fit_logistic_newton(X_comb, y_c1)

        calibration['models'][arm_name] = {
            'arm_dir': str(arm_dir),
            'oof_sha256': oof_receipt['sha256'],
            'c1_temperature': t_c1,
            'complete_cvs_temperature': t_full,
            'c1_thresholds': {
                'spec90': specificity_threshold(p_c1, y_c1, 0.90),
                'spec95': specificity_threshold(p_c1, y_c1, 0.95),
                'youden': youden_threshold(p_c1, y_c1),
            },
            'complete_cvs_thresholds': {
                'spec90': specificity_threshold(p_full, y_full, 0.90),
                'spec95': specificity_threshold(p_full, y_full, 0.95),
                'youden': youden_threshold(p_full, y_full),
            },
            'nested_fusion_rcs_beta_intercept_z_t_s1_s2': beta_comb.tolist(),
        }

        fold_shas = {}
        for fold in range(5):
            ckpt = arm_dir / f'fold_{fold}/best_weights.pt'
            assert ckpt.is_file(), f'Missing checkpoint {ckpt}'
            fold_shas[f'fold_{fold}'] = {'path': str(ckpt), 'sha256': sha256_file(ckpt)}
        weights_manifest['visual_arms'][arm_name] = {
            'oof_logits_sha256': oof_receipt['sha256'],
            'folds': fold_shas,
        }

    # Include H3 MS-TCN if completed
    h3_matches = sorted((train_dir / 'h3_mstcn').glob('*/h3_oof_complete.json'), key=lambda p: p.stat().st_mtime, reverse=True)
    if h3_matches:
        h3_dir = h3_matches[0].parent
        weights_manifest['h3_mstcn'] = {
            'dir': str(h3_dir),
            'h3_oof_complete_sha256': sha256_file(h3_matches[0]),
            'h3_recipe_sha256': sha256_file(h3_dir / 'h3_recipe.json'),
        }

    cal_path = freeze_dir / 'frozen_calibration_and_fusion.json'
    man_out_path = freeze_dir / 'frozen_weights_manifest_sha256.json'
    cal_path.write_text(json.dumps(calibration, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    man_out_path.write_text(json.dumps(weights_manifest, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

    osf_md = f"""# OSF Registration Update (05_freeze — Pre-Test Lock)

- **Original v2.0 Registration**: `osf.io/nvqfj` (2026-12-07 UTC, `protocol_v2_0.txt` SHA-256 `80a6991a0a89f78ad6499259eaab94dfcee40978bd18a9c4fbb28ff9ceb661c4`)
- **Pre-Visual v2.1.2 Decisions**: `previsual_decisions_v2_1_2_20261208.md` (SHA-256 `220a598abc9b81fa2b0c2441d48b61a2fe8bcd0252282d9eed74a8dd4b5bffd6`)
- **Final Consolidated Protocol**: `CVS_Audit_Protocol_v2_1_2_Final.md` (SHA-256 `35a5b037231ce3cb26aa551acb425e7979df5ff5020263a3a8792aea13aacd87`)
- **Final Freeze Timestamp (UTC)**: `{calibration['frozen_utc']}`
- **SAGES Official Test Set Status**: **ZERO ACCESS prior to this OSF update**

## Locked Stage 1 Resolutions (Engineering-Only, Zero Validation AUROC Use)
- `EndoViT` (Standard / IPW / GlobalWeight): `{res['EndoViT']}`
- `ConvNeXt-Base`: `{res['ConvNeXt-Base']}`
- `DINOv2-Large`: `{res['DINOv2-Large']}`

## Frozen Parameter & Weight Manifest Fingerprints
- `05_freeze/frozen_calibration_and_fusion.json`: `{sha256_file(cal_path)}`
- `05_freeze/frozen_weights_manifest_sha256.json`: `{sha256_file(man_out_path)}`
- `EndoViT_Standard` OOF SHA-256: `{calibration['models']['EndoViT_Standard']['oof_sha256']}`
- `EndoViT_IPW` OOF SHA-256: `{calibration['models']['EndoViT_IPW']['oof_sha256']}`
- `EndoViT_GlobalWeight` OOF SHA-256: `{calibration['models']['EndoViT_GlobalWeight']['oof_sha256']}`
- `ConvNeXt_Base` OOF SHA-256: `{calibration['models']['ConvNeXt_Base']['oof_sha256']}`
- `DINOv2_Large` OOF SHA-256: `{calibration['models']['DINOv2_Large']['oof_sha256']}`
"""
    osf_path = freeze_dir / 'osf_registration_update_ready_to_paste.md'
    osf_path.write_text(osf_md, encoding='utf-8')
    print('=== STAGE 4 FREEZE COMPLETE (ZERO TEST ACCESS) ===')
    print(osf_md)


if __name__ == '__main__':
    main()
