"""Credential-free checks for the Power BI candidate-mix publishing gate."""

import pandas as pd
import unittest

from powerbi.load_allocation_spend import validate_candidates


def _frames():
    sweep = pd.DataFrame({
        "allocation_id": ["a", "a", "b", "b"],
        "scenario_id": ["normal", "recession", "normal", "recession"],
        "total_spend": [500_000.0] * 4,
    })
    candidates = pd.DataFrame({
        "allocation_id": ["a", "b"],
        "spend_paid_search": [100_000.0, 200_000.0],
        "spend_paid_social": [100_000.0, 100_000.0],
        "spend_display": [100_000.0, 100_000.0],
        "spend_video": [100_000.0, 50_000.0],
        "spend_programmatic": [100_000.0, 50_000.0],
    })
    return sweep, candidates


class CandidateContractTests(unittest.TestCase):
    def test_accepts_exact_five_channel_budget(self):
        sweep, candidates = _frames()
        columns, budget = validate_candidates(sweep, candidates)
        self.assertEqual(len(columns), 5)
        self.assertEqual(budget, 500_000.0)

    def test_rejects_candidate_id_mismatch(self):
        sweep, candidates = _frames()
        candidates.loc[1, "allocation_id"] = "other"
        with self.assertRaisesRegex(ValueError, "do not match"):
            validate_candidates(sweep, candidates)

    def test_rejects_spend_that_does_not_reconcile(self):
        sweep, candidates = _frames()
        candidates.loc[0, "spend_video"] -= 1
        with self.assertRaisesRegex(ValueError, "does not sum"):
            validate_candidates(sweep, candidates)

    def test_rejects_negative_spend(self):
        sweep, candidates = _frames()
        candidates.loc[0, "spend_video"] = -1
        with self.assertRaisesRegex(ValueError, "invalid"):
            validate_candidates(sweep, candidates)
