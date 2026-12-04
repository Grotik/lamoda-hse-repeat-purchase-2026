import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.special import expit

from scripts import stack_l2


class TestStackLomo(unittest.TestCase):
    def test_blend_weights_and_disagreement_are_family_balanced(self) -> None:
        logits = np.array([[1.0, 2.0, 3.0, 3.0, 5.0, 6.0, 8.0, 7.0, 9.0, 2.0, 3.0, 4.0, 5.0]])
        regime = pd.DataFrame(0.0, index=[51], columns=stack_l2.REGIME_COLUMNS)
        fitted = stack_l2._stack_inputs(logits, regime.assign(unused_customer_id=51))
        family_scores = np.array([2.0, 4.0, 7.0, 8.0])
        np.testing.assert_allclose(fitted.offset, [0.85 * family_scores.mean() + 0.15 * 3.5])
        self.assertEqual(list(fitted.features), [
            *stack_l2.REGIME_COLUMNS, "std_logit", "lgb_minus_cat", "xgb_minus_cat", "stage2_minus_lgb",
        ])
        np.testing.assert_allclose(fitted.features.iloc[0, -4:], [family_scores.std(), -5.0, 1.0, 2.0])

    def test_holdout_labels_cannot_change_blend_residual_or_chosen_rounds(self) -> None:
        rng = np.random.default_rng(42)
        dates = np.repeat(["2022-01-01", "2022-02-01", "2022-03-01"], 100)
        risk = rng.normal(size=len(dates))
        signal = rng.normal(size=len(dates))
        y = rng.binomial(1, expit(risk + 2.0 * signal))
        logits = risk[:, None] + rng.normal(0, 0.25, size=(len(y), len(stack_l2.RUNS)))
        regime = pd.DataFrame(0.0, index=np.arange(len(y)), columns=stack_l2.REGIME_COLUMNS)
        regime["ov_p_div_g"] = signal
        march = dates == "2022-03-01"
        mutated = y.copy()
        mutated[march] = 1 - mutated[march]

        with (
            patch.object(stack_l2, "TREE_COUNTS", (2, 4, 6)),
            patch.dict(stack_l2.RESIDUAL_PARAMS, {"n_jobs": 1, "min_child_samples": 10}),
        ):
            blend, stack, counts = stack_l2.evaluate_lomo(logits, y, dates, regime)
            changed_blend, changed_stack, changed_counts = stack_l2.evaluate_lomo(logits, mutated, dates, regime)

        self.assertEqual(counts["2022-03-01"], changed_counts["2022-03-01"])
        np.testing.assert_array_equal(blend[march], changed_blend[march])
        np.testing.assert_array_equal(stack[march], changed_stack[march])
        self.assertGreater(np.max(np.abs(stack[march] - blend[march])), 0.01)
        self.assertTrue(np.all((stack > 0) & (stack < 1)))


if __name__ == "__main__":
    unittest.main()
