"""CPU-only verification of fit-only global C1 class weighting matching 03b IPW."""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def synthetic_rows(count=700):
    rows = [
        (f'case{i:04d}', j, t, i // 140, int((i + j) % 7 == 0))
        for i in range(count) for j, t in enumerate(reversed(range(5, 91, 5)))
    ]
    return pd.DataFrame(rows, columns=['video_name', 'frame_id', arm.TIME, 'fold', 'c1']).assign(complete_cvs=lambda x: x.c1)


class GlobalWeightCPUChecks(unittest.TestCase):
    def test_exact_total_class_weight_match_and_time_invariance(self):
        outer_fit = synthetic_rows(560)
        fit, hold = arm.inner_split(outer_fit, 42, np)
        self.assertEqual((fit.video_name.nunique(), hold.video_name.nunique()), (448, 112))

        for subset, stage in ((fit, 'inner_selection'), (outer_fit, 'outer_refit')):
            ipw_w, _ = debias.fit_time_ipw(subset, 10.0, stage)
            glob_w, table = arm.fit_global_class_weights(subset, 10.0, stage)
            self.assertEqual(set(glob_w), set(ipw_w))
            self.assertTrue({c for c, _ in glob_w}.isdisjoint(hold.video_name) if stage == 'inner_selection' else True)

            df = subset.assign(
                w_ipw=[ipw_w[k] for k in subset[['video_name', 'frame_id']].itertuples(index=False, name=None)],
                w_glob=[glob_w[k] for k in subset[['video_name', 'frame_id']].itertuples(index=False, name=None)],
            )
            # Exact total positive & negative weight match with 03b post-clip IPW
            self.assertAlmostEqual(df.loc[df.c1.eq(1), 'w_glob'].sum(), df.loc[df.c1.eq(1), 'w_ipw'].sum(), delta=1e-12)
            self.assertAlmostEqual(df.loc[df.c1.eq(0), 'w_glob'].sum(), df.loc[df.c1.eq(0), 'w_ipw'].sum(), delta=1e-12)
            self.assertAlmostEqual(df['w_glob'].mean(), 1.0, delta=1e-12)
            # Time invariance: exactly 1 unique weight for positive and 1 for negative across all 18 time points
            self.assertEqual(df.loc[df.c1.eq(1), 'w_glob'].nunique(), 1)
            self.assertEqual(df.loc[df.c1.eq(0), 'w_glob'].nunique(), 1)
            self.assertEqual(len(table), 18)

    def test_clipping_and_sparse_strata_match(self):
        rows = synthetic_rows(112)
        rows.loc[rows[arm.TIME].eq(90), 'c1'] = 0
        rows.loc[rows[arm.TIME].eq(85), 'c1'] = 0
        rows.loc[rows[arm.TIME].eq(85) & rows.video_name.eq('case0000'), 'c1'] = 1
        ipw_w, _ = debias.fit_time_ipw(rows, 10.0, 'outer_refit')
        glob_w, _ = arm.fit_global_class_weights(rows, 10.0, 'outer_refit')
        df = rows.assign(
            w_ipw=[ipw_w[k] for k in rows[['video_name', 'frame_id']].itertuples(index=False, name=None)],
            w_glob=[glob_w[k] for k in rows[['video_name', 'frame_id']].itertuples(index=False, name=None)],
        )
        self.assertTrue(np.isfinite(df['w_glob']).all())
        self.assertAlmostEqual(df.loc[df.c1.eq(1), 'w_glob'].sum(), df.loc[df.c1.eq(1), 'w_ipw'].sum(), delta=1e-12)
        self.assertAlmostEqual(df.loc[df.c1.eq(0), 'w_glob'].sum(), df.loc[df.c1.eq(0), 'w_ipw'].sum(), delta=1e-12)
        self.assertAlmostEqual(df['w_glob'].mean(), 1.0, delta=1e-12)
        self.assertEqual(df.loc[df.c1.eq(1), 'w_glob'].nunique(), 1)
        self.assertEqual(df.loc[df.c1.eq(0), 'w_glob'].nunique(), 1)

    def test_only_c1_loss_changes(self):
        import torch
        raw = torch.tensor([[1., -1., 2., 0.], [-1., 0., 2., 1.]], requires_grad=True)
        labels = torch.tensor([[1., 0., 1., 0.], [1., 0., 1., 1.]])
        base = torch.nn.functional.binary_cross_entropy_with_logits(raw, labels)
        weighted = arm.weighted_head_loss(raw, labels, [2.5, 0.5], torch)
        g0, = torch.autograd.grad(base, raw, retain_graph=True)
        g1, = torch.autograd.grad(weighted, raw)
        torch.testing.assert_close(g1[:, 1:], g0[:, 1:], rtol=0, atol=0)
        torch.testing.assert_close(g1[:, 0], g0[:, 0] * torch.tensor([2.5, 0.5]))

    def test_synthetic_oof_and_tamper_detection(self):
        rows = synthetic_rows()
        fingerprint = arm.signature({'cpu_synthetic': True})
        with TemporaryDirectory() as work:
            arm.TRAINING = root = Path(work).resolve()
            self.assertIsNone(arm.assemble_oof(root, rows, fingerprint, benchmark, pd, np))
            for fold in range(5):
                folder = root / f'fold_{fold}'
                folder.mkdir()
                validation = arm.split_fold(rows, fold, benchmark)[1]
                logits = validation[benchmark.KEYS].copy().assign(**{col: float(fold) for col in benchmark.LOGITS})
                for name in arm.fold_bundle(fold):
                    file = folder / name
                    if name == 'val_logits.csv':
                        logits.to_csv(file, index=False)
                    else:
                        file.write_text('synthetic artifact', encoding='utf-8')
                receipt = {'files': {name: benchmark.digest(folder / name) for name in arm.fold_bundle(fold)},
                           'signature': fingerprint, 'fold': fold}
                (folder / 'fold_complete.json').write_text(json.dumps(receipt), encoding='utf-8')
            result = arm.assemble_oof(root, rows, fingerprint, benchmark, pd, np)
            self.assertEqual(result['rows'], 12600)
            oof = arm.read_logits(root / 'oof_logits.csv', rows[benchmark.KEYS], benchmark, pd, np)
            np.testing.assert_array_equal(oof.c1_logit, rows.fold)
            (root / 'fold_0/fold0_global_weights.csv').write_text('changed', encoding='utf-8')
            with self.assertRaises(AssertionError):
                arm.assemble_oof(root, rows, fingerprint, benchmark, pd, np)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', type=Path, default=Path(__file__).with_name('03c_train_5fold_global_weight.py'))
    parser.add_argument('--debias', type=Path, default=Path(__file__).with_name('03b_train_5fold_debias.py'))
    parser.add_argument('--benchmark', type=Path, required=True)
    parser.add_argument('--without-torch', action='store_true')
    args = parser.parse_args()
    if any(Path('/dev').glob('nvidia[0-9]*')):
        raise RuntimeError('Run this test on a CPU-only host')
    compile(args.arm.read_bytes(), str(args.arm), 'exec')
    arm = load(args.arm, 'cvs_global_weight')
    assert hashlib.sha256(args.benchmark.read_bytes()).hexdigest() == arm.BENCHMARK_SHA256
    assert hashlib.sha256(args.debias.read_bytes()).hexdigest() == arm.DEBIAS_SHA256
    benchmark = load(args.benchmark, 'cvs_benchmark')
    debias = load(args.debias, 'cvs_debias')
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(GlobalWeightCPUChecks)
    if args.without_torch:
        suite = unittest.TestSuite(case for case in suite if case._testMethodName != 'test_only_c1_loss_changes')
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(0 if result.wasSuccessful() else 1)
