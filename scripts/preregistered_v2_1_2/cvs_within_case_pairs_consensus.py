"""Exact 10-second within-case C1 ranking with rater-consensus stratification.

Preserves the locked 10-second single interval (no 5s/15s/full-span variants)
and partitions discordant-label pairs into:
  - all_majority:    all 10s pairs with opposite C1 majority labels
  - both_unanimous:  both early and late frames have c1_unanimous == 1
  - any_discordant:  at least one frame has c1_unanimous == 0 (e.g., 2:1 vote)

Single-case degenerate CI guard:
  - M == 0 -> status 'unestimable_no_cases', point=None, ci95=None
  - M == 1 -> status 'unestimable_single_case', point=case_value, ci95=None
  - M >= 2 -> status 'estimable', point=mean, ci95 from paired whole-case bootstrap
"""
import argparse
from decimal import Decimal, InvalidOperation
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd


KEYS = ['case_id', 'frame_id']
INTERVAL_SECONDS = Decimal('10')
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 20261205
DIRECTIONS = ('early_positive_late_negative', 'early_negative_late_positive')
STRATA = ('all_majority', 'both_unanimous', 'any_discordant')


def normalize_keys(rows):
    data = rows.rename(columns={'video_name': 'case_id'}).copy()
    if data.columns.duplicated().any() or not set(KEYS).issubset(data.columns):
        raise ValueError('Expected unambiguous case_id/video_name and frame_id columns')
    if data[KEYS].isna().any().any():
        raise ValueError('Missing case/frame key')
    for key in KEYS:
        data[key] = data[key].astype(str)
        if data[key].str.strip().eq('').any():
            raise ValueError('Empty case/frame key')
    if data.duplicated(KEYS).any():
        raise ValueError('Duplicate case/frame key')
    return data


def align_logits(timeline, predictions, comparison=None):
    data = normalize_keys(timeline)
    sources = [('c1_logit', predictions)]
    if comparison is not None:
        sources.append(('comparison_c1_logit', comparison))
    for column, source in sources:
        scores = normalize_keys(source)
        if 'c1_logit' not in scores or column in data:
            raise ValueError('Missing raw C1 logits or colliding score column')
        scores = scores[KEYS + ['c1_logit']].rename(columns={'c1_logit': column})
        data = data.merge(scores, on=KEYS, how='outer', validate='one_to_one', indicator=True)
        if not data['_merge'].eq('both').all():
            raise ValueError('All model files must have exactly the timeline case/frame support')
        data = data.drop(columns='_merge')
    return data


def exact_time(value):
    try:
        number = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError('Invalid decimal time') from exc
    if not number.is_finite():
        raise ValueError('Nonfinite time')
    return number


def prepare(rows, score_columns):
    data = normalize_keys(rows)
    if data.empty or 'c1' not in data or not data['c1'].isin((0, 1)).all():
        raise ValueError('Supply a nonempty timeline of genuinely labelled binary C1 frames')
    if 'c1_unanimous' not in data or not data['c1_unanimous'].isin((0, 1)).all():
        raise ValueError('Supply binary c1_unanimous (0/1) rater-agreement column')
    time_columns = [name for name in ('time_seconds', 'seconds_before_first_clip') if name in data]
    if len(time_columns) != 1:
        raise ValueError('Supply exactly one chronological time column or seconds_before_first_clip')
    time_column = time_columns[0]
    data['_time'] = data[time_column].map(exact_time)
    if time_column == 'seconds_before_first_clip':
        if any(value < 0 for value in data['_time']):
            raise ValueError('seconds_before_first_clip must be nonnegative')
        data['_time'] = data['_time'].map(lambda value: -value)
    if data.duplicated(['case_id', '_time']).any():
        raise ValueError('Duplicate case/time key')
    if not score_columns or len(set(score_columns)) != len(score_columns):
        raise ValueError('Supply unique score column names')
    for column in score_columns:
        if column not in data:
            raise ValueError('Missing score column')
        data[column] = pd.to_numeric(data[column], errors='raise')
        if not np.isfinite(data[column].to_numpy(dtype=float)).all():
            raise ValueError('All raw logits must be finite')
    return data


def _summarize_metric(values, point, eligible_cases):
    valid = values[np.isfinite(values)]
    if eligible_cases == 0:
        return {
            'point': None,
            'ci95': None,
            'valid_bootstrap_draws': 0,
            'invalid_bootstrap_draws': BOOTSTRAP_DRAWS,
        }
    if eligible_cases == 1:
        return {
            'point': point,
            'ci95': None,
            'valid_bootstrap_draws': len(valid),
            'invalid_bootstrap_draws': BOOTSTRAP_DRAWS - len(valid),
            'ci_note': 'unestimable_single_case',
        }
    return {
        'point': point,
        'ci95': np.quantile(valid, (0.025, 0.975)).tolist() if len(valid) else None,
        'valid_bootstrap_draws': len(valid),
        'invalid_bootstrap_draws': BOOTSTRAP_DRAWS - len(valid),
    }


def within_case_consensus_audit(rows, *, score_columns=('c1_logit',)):
    """Exact 10s directional within-case audit stratified by rater consensus."""
    if len(score_columns) > 2:
        raise ValueError('At most two models are supported for a prespecified paired comparison')
    data = prepare(rows, score_columns)
    cases = sorted(data['case_id'].unique())
    n_cases = len(cases)
    n_models = len(score_columns)

    scores = {
        s: {d: np.full((n_cases, n_models), np.nan) for d in DIRECTIONS}
        for s in STRATA
    }
    pair_counts = {s: {d: 0 for d in DIRECTIONS} for s in STRATA}
    possible = missing = equal_labels = 0

    for index, case in enumerate(cases):
        group = data.loc[data.case_id.eq(case)]
        by_time = {row['_time']: row for row in group.to_dict('records')}
        credits = {s: {d: [] for d in DIRECTIONS} for s in STRATA}
        for time, early in by_time.items():
            late = by_time.get(time + INTERVAL_SECONDS)
            if late is None:
                missing += 1
                continue
            possible += 1
            if early['c1'] == late['c1']:
                equal_labels += 1
                continue
            direction = DIRECTIONS[0] if early['c1'] == 1 else DIRECTIONS[1]
            positive, negative = (early, late) if early['c1'] == 1 else (late, early)
            credit = [
                float(positive[col] > negative[col]) + 0.5 * float(positive[col] == negative[col])
                for col in score_columns
            ]
            both_u = int(early['c1_unanimous']) == 1 and int(late['c1_unanimous']) == 1
            target_strata = ('all_majority', 'both_unanimous' if both_u else 'any_discordant')
            for s in target_strata:
                credits[s][direction].append(credit)
                pair_counts[s][direction] += 1
        for s in STRATA:
            for d in DIRECTIONS:
                if credits[s][d]:
                    scores[s][d][index] = np.mean(credits[s][d], axis=0)

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = {
        s: {d: np.full((BOOTSTRAP_DRAWS, n_models), np.nan) for d in DIRECTIONS}
        for s in STRATA
    }
    for draw in range(BOOTSTRAP_DRAWS):
        sampled = rng.integers(n_cases, size=n_cases)
        for s in STRATA:
            for d in DIRECTIONS:
                vals = scores[s][d][sampled]
                valid = np.isfinite(vals[:, 0])
                if valid.any():
                    draws[s][d][draw] = vals[valid].mean(axis=0)

    result = {
        'interval_seconds': 10,
        'bootstrap_draws': BOOTSTRAP_DRAWS,
        'bootstrap_seed': BOOTSTRAP_SEED,
        'candidate_cases': n_cases,
        'labelled_frames': len(data),
        'exact_interval_pairs': possible,
        'frames_without_exact_later_partner': missing,
        'same_label_pairs_excluded': equal_labels,
        'strata': {},
    }
    for s in STRATA:
        result['strata'][s] = {}
        for d in DIRECTIONS:
            vals = scores[s][d]
            valid = np.isfinite(vals[:, 0])
            m_cases = int(valid.sum())
            if m_cases == 0:
                status = 'unestimable_no_cases'
                point = np.full(n_models, np.nan)
            elif m_cases == 1:
                status = 'unestimable_single_case'
                point = vals[valid].mean(axis=0)
            else:
                status = 'estimable'
                point = vals[valid].mean(axis=0)
            metrics = {
                col: _summarize_metric(
                    draws[s][d][:, i],
                    float(point[i]) if m_cases >= 1 else None,
                    m_cases,
                )
                for i, col in enumerate(score_columns)
            }
            if n_models == 2:
                metrics['second_minus_first'] = _summarize_metric(
                    draws[s][d][:, 1] - draws[s][d][:, 0],
                    float(point[1] - point[0]) if m_cases >= 1 else None,
                    m_cases,
                )
            result['strata'][s][d] = {
                'status': status,
                'eligible_cases': m_cases,
                'cases_without_eligible_pairs': n_cases - m_cases,
                'eligible_pairs': pair_counts[s][d],
                'metrics': metrics,
            }
    return result


def read_checked(path, expected):
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected.lower():
        raise ValueError(f'Hash mismatch: {path.name}')
    return pd.read_csv(io.BytesIO(payload), dtype=str, keep_default_na=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--timeline', type=Path, required=True)
    parser.add_argument('--timeline-sha256', required=True)
    parser.add_argument('--logits', type=Path, required=True)
    parser.add_argument('--logits-sha256', required=True)
    parser.add_argument('--comparison-logits', type=Path)
    parser.add_argument('--comparison-logits-sha256')
    args = parser.parse_args()
    if bool(args.comparison_logits) != bool(args.comparison_logits_sha256):
        parser.error('Comparison path and SHA256 must be supplied together')
    timeline = read_checked(args.timeline, args.timeline_sha256)
    timeline['c1'] = pd.to_numeric(timeline['c1'], errors='raise')
    timeline['c1_unanimous'] = pd.to_numeric(timeline['c1_unanimous'], errors='raise')
    predictions = read_checked(args.logits, args.logits_sha256)
    comparison = read_checked(args.comparison_logits, args.comparison_logits_sha256) if args.comparison_logits else None
    rows = align_logits(timeline, predictions, comparison)
    columns = ('c1_logit', 'comparison_c1_logit') if comparison is not None else ('c1_logit',)
    result = within_case_consensus_audit(rows, score_columns=columns)
    result['input_sha256'] = {
        'timeline': args.timeline_sha256,
        'logits': args.logits_sha256,
        'comparison_logits': args.comparison_logits_sha256,
    }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
