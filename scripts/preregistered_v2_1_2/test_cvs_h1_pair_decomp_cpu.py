"""CPU-only verification of H1 pair-composition exact identity decomposition."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from cvs_h1_pair_decomp import (
    BOOTSTRAP_SEED, DRAWS, GRID, KEYS, TIME, align_pair_predictions, pair_decomposition,
)


PROJECT = Path('/content/drive/MyDrive/CVS_Audit_v2')
OOF = PROJECT / '02_preprocessing/pre_gpu_audit/seed42_dev/06_predictions/sages_train_time_only_oof.csv'
OOF_SHA = 'e70c86a2199f088ae3c44cfbf7f638f8a283256fed8396a239d504f99cc372ac'


def checked_bytes(path, expected):
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError(f'Unexpected locked bytes: {path.name}')
    return payload


def explicit_decomp(rows):
    pos = rows.loc[rows.c1.eq(1)]
    neg = rows.loc[rows.c1.eq(0)]
    pairs = pos.merge(neg, how='cross', suffixes=('_p', '_n'))
    same = pairs[f'{TIME}_p'].eq(pairs[f'{TIME}_n'])
    ua = (pairs.score_a_p > pairs.score_a_n) + 0.5 * (pairs.score_a_p == pairs.score_a_n)
    ub = (pairs.score_b_p > pairs.score_b_n) + 0.5 * (pairs.score_b_p == pairs.score_b_n)
    q = float(same.mean())
    delta_global = float((ua - ub).mean())
    same_c = float(((ua - ub) * same).sum() / len(pairs))
    cross_c = float(((ua - ub) * (~same)).sum() / len(pairs))
    return delta_global, q, same_c, cross_c


class H1PairDecompChecks(unittest.TestCase):
    def test_exact_identity_matches_explicit_pairs(self):
        raw = pd.DataFrame([
            ('a', 1, 5, 1, 3.0, 2.0), ('a', 2, 10, 0, 1.0, 1.5),
            ('b', 1, 5, 0, 3.0, 1.0), ('b', 2, 10, 1, 0.0, 2.5),
            ('c', 1, 5, 1, 4.0, 2.0), ('c', 2, 10, 0, 2.0, 1.0),
            ('d', 1, 5, 0, 0.5, 0.5), ('d', 2, 10, 1, 2.5, 1.5),
        ], columns=KEYS + [TIME, 'c1', 'score_a', 'score_b'])
        res = pair_decomposition(raw)
        dg, q, sc, cc = explicit_decomp(raw)
        m = res['metrics']
        self.assertAlmostEqual(m['delta_global_auroc']['point'], dg, delta=1e-15)
        self.assertAlmostEqual(m['q_same_time_pair_fraction']['point'], q, delta=1e-15)
        self.assertAlmostEqual(m['same_time_contribution']['point'], sc, delta=1e-15)
        self.assertAlmostEqual(m['cross_time_contribution']['point'], cc, delta=1e-15)
        self.assertLess(res['identity_max_abs_error'], 1e-12)

    def test_complete_18_point_grid_upper_bound(self):
        rng = np.random.default_rng(7)
        rows = []
        for i in range(60):
            for j, t in enumerate(GRID):
                y = int(rng.random() < (0.05 + 0.4 * (90 - t) / 85.0))
                rows.append((f'c{i:03d}', j, t, y, rng.normal(), rng.normal()))
        df = pd.DataFrame(rows, columns=KEYS + [TIME, 'c1', 'score_a', 'score_b'])
        res = pair_decomposition(df)
        q = res['metrics']['q_same_time_pair_fraction']['point']
        self.assertLessEqual(q, 1.0 / 18.0 + 1e-12)
        self.assertLess(res['identity_max_abs_error'], 1e-12)

    def test_locked_time_only_oof_regression(self):
        if not check_locked:
            self.skipTest('Locked Drive OOF check was not requested on this host')
        rows = pd.read_csv(io.BytesIO(checked_bytes(OOF, OOF_SHA)), dtype={'case_id': str},
                           float_precision='round_trip')
        res = pair_decomposition(rows, score_a='time_only_18bin', score_b='time_only_rcs')
        m = res['metrics']
        self.assertEqual(m['delta_global_auroc']['n_valid'], DRAWS)
        self.assertLessEqual(m['q_same_time_pair_fraction']['point'], 1.0 / 18.0 + 1e-12)
        self.assertLess(res['identity_max_abs_error'], 1e-12)
        self.assertAlmostEqual(
            m['same_time_contribution']['point'] + m['cross_time_contribution']['point'],
            m['delta_global_auroc']['point'],
            delta=1e-12,
        )
        print('LOCKED_TIME_ONLY_DECOMP', json.dumps(res, allow_nan=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--locked-time-only', action='store_true')
    check_locked = parser.parse_args().locked_time_only
    if any(Path('/dev').glob('nvidia[0-9]*')):
        raise RuntimeError('Run this test on a CPU-only host')
    unittest.main(argv=[__file__], verbosity=2)
