"""Exact pair-composition identity decomposition for H1 global delta-AUROC.

For any two locked C1 prediction series (A minus B) on identical case/frame
support and time strata, decomposes:
    delta_global_auroc = same_time_contribution + cross_time_contribution
where:
    q = sum_t (n_+t * n_-t) / (N_+ * N_-)
    same_time_contribution  = q * (AUROC_same(A) - AUROC_same(B))
    cross_time_contribution = (1 - q) * (AUROC_cross(A) - AUROC_cross(B))
On SAGES complete 18-point grids, q <= 1/18 = 5.56% (at least 94.44% cross-time).
"""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


CASE = 'case_id'
TIME = 'seconds_before_first_clip'
GRID = tuple(range(5, 91, 5))
DRAWS = 2000
BOOTSTRAP_SEED = 20261205
KEYS = [CASE, 'frame_id']
METRICS = (
    'delta_global_auroc',
    'q_same_time_pair_fraction',
    'same_time_contribution',
    'cross_time_contribution',
    'delta_same_time_auroc',
    'delta_cross_time_auroc',
)


def align_pair_predictions(timeline, pred_a, pred_b, *, score_a='c1_logit', score_b='c1_logit'):
    """Align timeline and two locked prediction tables one-to-one on case/frame keys."""
    def norm(df):
        out = df.rename(columns={'video_name': CASE}).copy()
        if out.columns.duplicated().any():
            raise ValueError('Duplicate column names')
        if not set(KEYS).issubset(out.columns) or out[KEYS].isna().any().any():
            raise ValueError('Missing case/frame keys')
        for k in KEYS:
            out[k] = out[k].astype(str)
        if out.duplicated(KEYS).any():
            raise ValueError('Duplicate case/frame keys')
        return out

    base = norm(timeline)[KEYS + [TIME, 'c1']]
    a = norm(pred_a)[KEYS + [score_a]].rename(columns={score_a: 'score_a'})
    b = norm(pred_b)[KEYS + [score_b]].rename(columns={score_b: 'score_b'})
    for part in (a, b):
        base = base.merge(part, on=KEYS, how='outer', validate='one_to_one', indicator=True)
        if not base['_merge'].eq('both').all():
            raise ValueError('Prediction and timeline files must share identical case/frame support')
        base = base.drop(columns='_merge')
    return base


def _plan(y, score, case_index):
    order = np.argsort(score, kind='stable')
    ranked = score[order]
    tie_starts = np.r_[0, np.flatnonzero(ranked[1:] != ranked[:-1]) + 1]
    return y[order], case_index[order], tie_starts


def _weighted_counts(ranks, multiplicity):
    y, case_index, tie_starts = ranks
    weights = multiplicity[case_index]
    pos = np.add.reduceat(weights * y, tie_starts).astype(float)
    neg = np.add.reduceat(weights * (1 - y), tie_starts).astype(float)
    return float(pos @ (np.cumsum(neg) - 0.5 * neg)), float(pos.sum() * neg.sum())


def _ratio(num, den):
    return num / den if den else None


def pair_decomposition(rows, *, score_a='score_a', score_b='score_b', enforce_sages_grid=True):
    """Compute exact H1 same-time/cross-time decomposition with whole-case bootstrap."""
    data = rows[KEYS + [TIME, 'c1', score_a, score_b]]
    if (data.empty or data.isna().any().any() or data.duplicated(KEYS).any()
            or data.duplicated([CASE, TIME]).any() or not data.c1.isin((0, 1)).all()):
        raise ValueError('Expected unique case/frame and case/time rows with binary C1')
    if enforce_sages_grid and not data[TIME].isin(GRID).all():
        raise ValueError('Time values must lie on the locked SAGES 5..90s grid')
    labels = data.c1.to_numpy(dtype=np.int64)
    sa = data[score_a].to_numpy(dtype=float)
    sb = data[score_b].to_numpy(dtype=float)
    if not (np.isfinite(sa).all() and np.isfinite(sb).all()):
        raise ValueError('All scores must be finite')
    times = data[TIME].to_numpy()
    cases, case_index = np.unique(data[CASE].to_numpy(dtype=str), return_inverse=True)

    glob_a = _plan(labels, sa, case_index)
    glob_b = _plan(labels, sb, case_index)
    strata_a, strata_b = [], []
    for t in np.unique(times):
        mask = times == t
        strata_a.append(_plan(labels[mask], sa[mask], case_index[mask]))
        strata_b.append(_plan(labels[mask], sb[mask], case_index[mask]))

    def measures(multiplicity):
        u_ga, p_g = _weighted_counts(glob_a, multiplicity)
        u_gb, p_gb = _weighted_counts(glob_b, multiplicity)
        assert math.isclose(p_g, p_gb, rel_tol=0.0, abs_tol=1e-9)
        if p_g == 0.0:
            return (None,) * len(METRICS)
        same_a = [_weighted_counts(s, multiplicity) for s in strata_a]
        same_b = [_weighted_counts(s, multiplicity) for s in strata_b]
        u_sa = sum(u for u, _ in same_a)
        u_sb = sum(u for u, _ in same_b)
        p_s = sum(p for _, p in same_a)
        p_c = p_g - p_s
        u_ca = u_ga - u_sa
        u_cb = u_gb - u_sb

        q = p_s / p_g
        delta_global = (u_ga - u_gb) / p_g
        same_contrib = (u_sa - u_sb) / p_g
        cross_contrib = (u_ca - u_cb) / p_g
        if not math.isclose(same_contrib + cross_contrib, delta_global, rel_tol=0.0, abs_tol=1e-12):
            raise AssertionError('H1 pair decomposition identity violated')
        delta_same = _ratio(u_sa - u_sb, p_s)
        delta_cross = _ratio(u_ca - u_cb, p_c)
        if delta_same is not None:
            assert math.isclose(q * delta_same, same_contrib, rel_tol=0.0, abs_tol=1e-12)
        if delta_cross is not None:
            assert math.isclose((1.0 - q) * delta_cross, cross_contrib, rel_tol=0.0, abs_tol=1e-12)
        return delta_global, q, same_contrib, cross_contrib, delta_same, delta_cross

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    point = measures(np.ones(len(cases), dtype=int))
    replicates = [[] for _ in METRICS]
    for _ in range(DRAWS):
        multiplicity = np.bincount(rng.integers(len(cases), size=len(cases)), minlength=len(cases))
        for bucket, value in zip(replicates, measures(multiplicity), strict=True):
            if value is not None:
                bucket.append(value)

    results = {}
    for name, est, vals in zip(METRICS, point, replicates, strict=True):
        results[name] = {
            'point': est,
            'ci95': np.quantile(vals, (0.025, 0.975)).tolist() if vals else None,
            'n_valid': len(vals),
        }
    return {
        'cases': len(cases),
        'frames': len(data),
        'bootstrap_draws': DRAWS,
        'bootstrap_seed': BOOTSTRAP_SEED,
        'identity_max_abs_error': abs(
            (point[2] + point[3]) - point[0]
        ) if point[0] is not None else None,
        'metrics': results,
    }


def read_checked(path, expected):
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected.lower():
        raise ValueError(f'Hash mismatch: {path.name}')
    return pd.read_csv(io.BytesIO(payload), dtype={CASE: str, 'video_name': str}, float_precision='round_trip')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--timeline', type=Path, required=True)
    parser.add_argument('--timeline-sha256', required=True)
    parser.add_argument('--model-a', type=Path, required=True)
    parser.add_argument('--model-a-sha256', required=True)
    parser.add_argument('--model-b', type=Path, required=True)
    parser.add_argument('--model-b-sha256', required=True)
    parser.add_argument('--score-a', default='c1_logit')
    parser.add_argument('--score-b', default='c1_logit')
    args = parser.parse_args()
    rows = align_pair_predictions(
        read_checked(args.timeline, args.timeline_sha256),
        read_checked(args.model_a, args.model_a_sha256),
        read_checked(args.model_b, args.model_b_sha256),
        score_a=args.score_a,
        score_b=args.score_b,
    )
    res = pair_decomposition(rows)
    res['input_sha256'] = {
        'timeline': args.timeline_sha256,
        'model_a': args.model_a_sha256,
        'model_b': args.model_b_sha256,
    }
    print(json.dumps(res, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
