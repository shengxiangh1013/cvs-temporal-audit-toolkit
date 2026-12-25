"""CPU-only verification of consensus-stratified 10s within-case ranking and M=1 guard."""
import json
from pathlib import Path
import unittest

import pandas as pd

from cvs_within_case_pairs_consensus import within_case_consensus_audit


class ConsensusPairsChecks(unittest.TestCase):
    def test_stratification_and_single_case_ci_guard(self):
        # Case c1: both_unanimous Early+/Late- (credit m1=1.0, m2=0.0)
        # Case c2: any_discordant Early+/Late- (credit m1=0.0, m2=1.0)
        # Case c3: any_discordant Early+/Late- (credit m1=0.5, m2=1.0)
        # No Early-/Late+ pairs at all -> unestimable_no_cases
        rows = pd.DataFrame([
            ('c1', '0', 0, 1, 1, 2.0, 0.5),
            ('c1', '1', 10, 0, 1, 1.0, 1.5),
            ('c2', '0', 0, 1, 0, 0.5, 2.0),
            ('c2', '1', 10, 0, 1, 1.5, 1.0),
            ('c3', '0', 0, 1, 1, 1.0, 2.0),
            ('c3', '1', 10, 0, 0, 1.0, 0.0),
        ], columns=['case_id', 'frame_id', 'time_seconds', 'c1', 'c1_unanimous', 'm1', 'm2'])

        res = within_case_consensus_audit(rows, score_columns=('m1', 'm2'))
        s = res['strata']

        # all_majority Early+/Late-: 3 cases -> estimable
        am = s['all_majority']['early_positive_late_negative']
        self.assertEqual(am['status'], 'estimable')
        self.assertEqual(am['eligible_cases'], 3)
        self.assertEqual(am['eligible_pairs'], 3)
        self.assertAlmostEqual(am['metrics']['m1']['point'], 0.5)
        self.assertAlmostEqual(am['metrics']['m2']['point'], 2.0 / 3.0)
        self.assertIsNotNone(am['metrics']['second_minus_first']['ci95'])

        # both_unanimous Early+/Late-: ONLY 1 case (c1) -> unestimable_single_case, ci95 MUST be None!
        bu = s['both_unanimous']['early_positive_late_negative']
        self.assertEqual(bu['status'], 'unestimable_single_case')
        self.assertEqual(bu['eligible_cases'], 1)
        self.assertEqual(bu['eligible_pairs'], 1)
        self.assertEqual(bu['metrics']['m1']['point'], 1.0)
        self.assertIsNone(bu['metrics']['m1']['ci95'])
        self.assertIsNone(bu['metrics']['second_minus_first']['ci95'])
        self.assertEqual(bu['metrics']['m1']['ci_note'], 'unestimable_single_case')

        # any_discordant Early+/Late-: 2 cases (c2, c3) -> estimable
        ad = s['any_discordant']['early_positive_late_negative']
        self.assertEqual(ad['status'], 'estimable')
        self.assertEqual(ad['eligible_cases'], 2)
        self.assertEqual(ad['eligible_pairs'], 2)
        self.assertAlmostEqual(ad['metrics']['m1']['point'], 0.25)
        self.assertAlmostEqual(ad['metrics']['m2']['point'], 1.0)
        self.assertIsNotNone(ad['metrics']['second_minus_first']['ci95'])

        # Early-/Late+: 0 cases -> unestimable_no_cases
        empty = s['all_majority']['early_negative_late_positive']
        self.assertEqual(empty['status'], 'unestimable_no_cases')
        self.assertEqual(empty['eligible_cases'], 0)
        self.assertIsNone(empty['metrics']['m1']['point'])
        self.assertIsNone(empty['metrics']['m1']['ci95'])

        json.dumps(res, allow_nan=False)

    def test_seconds_before_first_clip_sign_reversal(self):
        rows = pd.DataFrame([
            ('c1', '0', 90, 1, 1, 2.0),
            ('c1', '1', 80, 0, 1, 1.0),
            ('c2', '0', 90, 1, 1, 2.0),
            ('c2', '1', 80, 0, 1, 1.0),
        ], columns=['case_id', 'frame_id', 'seconds_before_first_clip', 'c1', 'c1_unanimous', 'c1_logit'])
        res = within_case_consensus_audit(rows, score_columns=('c1_logit',))
        bu = res['strata']['both_unanimous']['early_positive_late_negative']
        self.assertEqual(bu['status'], 'estimable')
        self.assertEqual(bu['eligible_cases'], 2)
        self.assertEqual(bu['metrics']['c1_logit']['point'], 1.0)


if __name__ == '__main__':
    if any(Path('/dev').glob('nvidia[0-9]*')):
        raise RuntimeError('Run this test on a CPU-only host')
    unittest.main(verbosity=2)
