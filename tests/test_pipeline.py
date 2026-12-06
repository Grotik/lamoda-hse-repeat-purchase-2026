"""Unit and end-to-end smoke tests for the Lamoda HSE 2026 pipeline."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.model_selection import StratifiedKFold

from src.config import PipelinePaths
from src.data import prepare_customer_orders
from src.experiment import _ranking_fit_kwargs, _select_fold_features, run_experiment
from src.features.infold import InFoldCatalogTransformer
from src.features.infold_basket import InFoldBasketSequenceTransformer, _aggregate_basket_scores, _basket_lobo_messages
from src.features.infold_pair import InFoldCategoryPairTransformer, _aggregate_scores, _loco_messages
from src.features.registry import build_feature_matrix
from src.metrics import ap_at_k, evaluate_predictions, top_k_tie_ratio
from src.models.gbdt import CatBoostModel, LightGBMModel, _cohort_query_order
from src.models.registry import create_model
from src.submission import validate_submission


class TestMetrics(unittest.TestCase):
    def test_ap_at_20_perfect_and_edge_cases(self) -> None:
        # N=10, K=ceil(2.0)=2, N_pos=4 -> denom=min(2,4)=2
        y_true = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
        y_score = np.linspace(1.0, 0.1, 10)
        self.assertAlmostEqual(ap_at_k(y_true, y_score), 1.0, places=10)

        # N_pos < K: N=10, K=2, N_pos=1 -> denom=min(2,1)=1
        y_true_sparse = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        self.assertAlmostEqual(ap_at_k(y_true_sparse, y_score), 1.0, places=10)

        # Hand-calculated: top 2 are [1, 0] with N_pos=3 -> denom=2, sum=1/1=1 -> 0.5
        y_true_half = np.array([1, 0, 1, 1, 0, 0, 0, 0, 0, 0])
        self.assertAlmostEqual(ap_at_k(y_true_half, y_score), 0.5, places=10)

        # Hand-calculated: top 2 are [0, 1] with N_pos=3 -> denom=2, sum=0 + 1/2 -> 0.25
        y_true_second = np.array([0, 1, 1, 1, 0, 0, 0, 0, 0, 0])
        self.assertAlmostEqual(ap_at_k(y_true_second, y_score), 0.25, places=10)

        # Ceiling check: N=11 -> K=ceil(2.2)=3. Top 3 are [1, 0, 1], N_pos=4 -> denom=3
        # P@1=1.0, P@3=2/3 -> (1 + 2/3) / 3 = 5/9
        y_11 = np.array([1, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0])
        s_11 = np.linspace(1.0, 0.0, 11)
        self.assertAlmostEqual(ap_at_k(y_11, s_11), 5.0 / 9.0, places=10)

        # All zero targets
        self.assertEqual(ap_at_k(np.zeros(10, dtype=int), y_score), 0.0)

        # NaN raises
        bad = y_score.copy()
        bad[0] = np.nan
        with self.assertRaises(ValueError):
            ap_at_k(y_true, bad)

    def test_evaluate_predictions_per_date(self) -> None:
        y = np.array([1, 0, 0, 0, 0, 0, 1, 0, 0, 0])
        s = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.9, 0.8, 0.7, 0.6, 0.5])
        dates = ["2022-01-01"] * 5 + ["2022-02-01"] * 5
        # Jan: K=1, top1 is y=1 -> AP=1.0
        # Feb: K=1, top1 is y=0 -> AP=0.0
        res = evaluate_predictions(y, s, scoring_dates=dates)
        self.assertAlmostEqual(res["per_date_ap20"]["2022-01-01"], 1.0)
        self.assertAlmostEqual(res["per_date_ap20"]["2022-02-01"], 0.0)
        self.assertAlmostEqual(res["mean_monthly_ap20"], 0.5)
        self.assertAlmostEqual(top_k_tie_ratio(np.array([0.5] * 10)), 0.5)


class TestLeakageAndSubmission(unittest.TestCase):
    def test_temporal_lag_filter(self) -> None:
        targets = pd.DataFrame(
            {"customer_id": [1], "scoring_date": pd.to_datetime(["2022-01-15"])}
        )
        # Cutoff = 2022-01-01. Order on 2022-01-01 is valid; 2022-01-02 is a leak!
        orders = pd.DataFrame(
            {
                "customer_id": [1, 1, 1],
                "order_id": [10, 11, 12],
                "order_date": pd.to_datetime(["2021-12-20", "2022-01-01", "2022-01-02"]),
                "product_id": [100, 101, 102],
                "paid_price": [1000.0, 2000.0, 3000.0],
                "loyalty_percent": [5.0, 5.0, 10.0],
                "discount_percent": [0.0, 10.0, 20.0],
            }
        )
        filtered, audit = prepare_customer_orders(targets, orders, lag_days=14)
        self.assertEqual(len(filtered), 2)
        self.assertEqual(audit["rows_dropped_future_leak"], 1)
        self.assertEqual(set(filtered["order_id"]), {10, 11})

        with self.assertRaises(ValueError):
            prepare_customer_orders(
                targets, orders, lag_days=14, raise_on_future_leak=True
            )

    def test_submission_validation(self) -> None:
        sample = pd.DataFrame({"customer_id": [10, 20, 30], "score": [0.5, 0.5, 0.5]})
        good = pd.DataFrame({"customer_id": [10, 20, 30], "score": [0.1, 0.5, 0.9]})
        stats = validate_submission(good, sample)
        self.assertEqual(stats["n_rows"], 3)

        # Wrong order
        wrong_order = pd.DataFrame({"customer_id": [20, 10, 30], "score": [0.1, 0.5, 0.9]})
        with self.assertRaises(ValueError):
            validate_submission(wrong_order, sample)

        # Constant
        const_sub = pd.DataFrame({"customer_id": [10, 20, 30], "score": [0.5, 0.5, 0.5]})
        with self.assertRaises(ValueError):
            validate_submission(const_sub, sample)


class TestSessionsRhythm(unittest.TestCase):
    def test_sessions_order_days_and_cutoff(self) -> None:
        targets = pd.DataFrame(
            {
                "customer_id": [2, 1, 3, 4],
                "scoring_date": ["2022-05-01", "2022-04-01", "2022-05-01", "2022-05-01"],
            }
        )
        order_rows = [
            (1, 10, "2022-01-01"),
            (1, 11, "2022-01-15"),
            (1, 12, "2022-02-01"),
            (1, 13, "2022-02-13"),
            (1, 14, "2022-03-01"),
            (1, 15, "2022-03-08"),
            (1, 16, "2022-03-08"),
            (1, 16, "2022-03-08"),  # Another item in the same basket.
            (1, 17, "2022-03-11"),
            (1, 18, "2022-03-18"),  # Exactly at the cutoff.
            (1, 19, "2022-03-19"),  # After the cutoff.
            (2, 20, "2022-03-01"),
            (2, 21, "2022-03-22"),
            (4, 22, "2022-02-10"),
        ]
        orders = pd.DataFrame(order_rows, columns=["customer_id", "order_id", "order_date"]).assign(
            product_id=100, paid_price=10.0, loyalty_percent=0.0, discount_percent=0.0
        )
        products = pd.DataFrame({"product_id": [100]})
        blocks = ["sessions_rhythm"]
        result, meta = build_feature_matrix(targets, orders, products, block_names=blocks)
        without_future, _ = build_feature_matrix(
            targets, orders.loc[orders["order_id"] != 19], products, block_names=blocks
        )
        empty, _ = build_feature_matrix(targets, orders.iloc[:0], products, block_names=blocks)
        self.assertEqual(meta["audit"]["rows_dropped_future_leak"], 1)
        pd.testing.assert_frame_equal(result, without_future)
        pd.testing.assert_index_equal(result.columns, empty.columns)
        self.assertEqual(result.shape, (4, 56))
        self.assertFalse(np.isinf(result.to_numpy()).any())

        features = result.set_axis(targets["customer_id"])
        expected = {
            "n_order_days": 8,
            "orders_per_order_day": 9 / 8,
            "same_day_order_share": 2 / 9,
            "n_sessions_7d": 5,
            "n_sessions_14d": 3,
            "orders_per_session_7d": 9 / 5,
            "orders_per_session_14d": 3,
            "burst_order_share_3d": 2 / 8,
            "burst_order_share_7d": 4 / 8,
            "sessions7_30d": 1,
            "sessions7_60d": 3,
            "sessions7_90d": 5,
            "decay_sessions7_hl30": np.exp2(-np.array([0, 33, 45, 62, 76]) / 30).sum(),
            "s7_gap_mean": 14.75,
            "s7_gap_median": 15,
            "s7_gap_min": 12,
            "s7_gap_max": 17,
            "s7_gap_last": 16,
            "last1_days_ago": 0,
            "last2_days_ago": 7,
            "last5_days_ago": 33,
            "last_day_gap_1": 7,
            "last_day_gap_2": 3,
            "last_day_gap_3": 7,
            "day_gap_diff_1_2": 4,
            "day_gap_ratio_1_2": 7 / 3,
            "active_weeks_all": 7,
            "active_months_90d": 3,
            "active_month_density": 3 / (76 / 30 + 1),
            "months_since_last_order_month": 0,
            "recent_active_month_streak": 3,
            "tx_rate_per_90d": 5 / ((76 + 30) / 90),
        }
        for name, value in expected.items():
            with self.subTest(feature=name):
                self.assertAlmostEqual(float(features.loc[1, name]), value, places=6)

        self.assertEqual(features.loc[2, "months_since_last_order_month"], 1)
        self.assertEqual(features.loc[2, "recent_active_month_streak"], 1)
        self.assertEqual(features.loc[4, "recent_active_month_streak"], 0)
        self.assertEqual(features.loc[3, "n_sessions_7d"], 0)
        self.assertTrue(np.isnan(features.loc[3, "last1_days_ago"]))
        self.assertTrue(np.isnan(features.loc[2, "last3_days_ago"]))
        recency, tenure = 26, 47
        alive = 1 / (1 + (recency / (tenure + 1)) ** 2)
        self.assertAlmostEqual(float(features.loc[2, "p_alive_empirical"]), alive)
        self.assertAlmostEqual(
            float(features.loc[2, "gamma_hazard_90d"]), alive * -np.expm1(-90 / (21 + 1))
        )


class TestTempoCycles(unittest.TestCase):
    def setUp(self) -> None:
        self.targets = pd.DataFrame(
            {"customer_id": [2, 1, 3, 4], "scoring_date": ["2022-05-01"] * 4}
        )
        cutoff = pd.Timestamp("2022-04-17")
        self.orders = pd.DataFrame(
            [
                (1, 10, 400, 100, 100, 0, 0),
                (1, 11, 110, 100, 72, 10, 20),
                (1, 12, 50, 101, 80, 20, 0),
                (1, 13, 0, 100, 45, 10, 50),
                (1, 13, 0, 102, 50, 10, 0),
                (1, 14, -1, 101, 1000, 30, 80),
                (2, 20, 100, 101, 20, 0, 0),
                (2, 20, 100, 101, 20, 0, 0),
                (4, 40, 0, 100, 30, 0, 0),
                (4, 41, 0, 102, 40, 0, 0),
            ],
            columns=[
                "customer_id", "order_id", "age", "product_id", "paid_price",
                "loyalty_percent", "discount_percent",
            ],
        )
        self.orders["order_date"] = cutoff - pd.to_timedelta(self.orders.pop("age"), unit="D")
        self.products = pd.DataFrame(
            {
                "product_id": [100, 101, 102],
                "brand": ["A", "B", "C"],
                "category": ["CLOTHES", "FOOTWEAR", "CLOTHES"],
                "category2": ["TOPS", "SHOES", "TOPS"],
                "gender_product": ["WOMEN"] * 3,
            }
        )

    def test_signed_cycles_behavior_and_cutoff(self) -> None:
        def build(orders):
            return build_feature_matrix(self.targets, orders, self.products, ["tempo_cycles"])

        matrix, meta = build(self.orders)
        without_future, _ = build(self.orders.loc[self.orders["order_id"].ne(14)])
        empty, _ = build(self.orders.iloc[:0])
        self.assertEqual(meta["audit"]["rows_dropped_future_leak"], 1)
        pd.testing.assert_frame_equal(matrix, without_future)
        pd.testing.assert_index_equal(matrix.columns, empty.columns)
        self.assertEqual(matrix.shape, (4, 55))
        self.assertTrue(matrix.dtypes.eq(np.dtype("float32")).all())
        self.assertFalse(np.isinf(matrix.to_numpy()).any())

        features = matrix.set_axis(self.targets["customer_id"])
        base_sum = 400 + 50 / 0.9
        expected = {
            "p_med": 46, "d_med": -60, "p_mean": 400 / 3 - 14,
            "p_q25": 41, "p_q75": 161, "p_m3": 46, "p_365": 41,
            "p_2med": 106, "p_3med": 166, "phase_med": 14 / 60,
            "n_cycles_90": 90 / 61, "p_med_abs45": 1, "p_med_dist_core": 0,
            "p_med_in_core": 1, "p_med_in_dead": 0, "pure_x_p_med": -999,
            "n_cat_all": 2, "dom_cat_item_share": 0.8, "cat_hhi": 0.8**2 + 0.2**2,
            "dom_cat_ord_share": 0.75, "dom_cat_spend_share": 267 / 347,
            "dom_share_x_in_core": 0.8, "active_m6": 3, "active_m12": 3, "active_m24": 4,
            "active_m6_ratio": 0.5, "loy_gain_from_first": 10, "loy_drop_from_max": 10,
            "loy_nz_ord_share": 0.75, "tryon_ratio_mean": 1.25, "tryon_ratio_max": 2,
            "prod_repeat_cnt": 1, "true_bp_sum": base_sum, "true_eff_disc": 1 - 347 / base_sum,
        }
        for feature, value in expected.items():
            with self.subTest(feature=feature):
                self.assertAlmostEqual(float(features.loc[1, feature]), value, delta=3e-5)
        self.assertTrue(np.isnan(features.loc[2, "p_med"]))
        self.assertEqual(features.loc[2, "has_prod_rep"], 0)
        self.assertEqual(features.loc[3, "active_m24"], 0)
        self.assertEqual(features.loc[4, "p_med"], -14)
        self.assertEqual(features.loc[4, "p_med_in_lag"], 1)
        self.assertEqual(features.loc[4, "g_med_x_in_lag"], 0)
        self.assertTrue(np.isnan(features.loc[4, "phase_med"]))
        self.assertTrue(np.isnan(features.loc[4, "p_med_over_g_med"]))

    def test_window_boundary_indicators(self) -> None:
        phases = np.array([-14, 0, 1, 20, 21, 70, 71, 89, 90, 104, 105])
        customers = np.arange(len(phases))
        cutoff = pd.Timestamp("2022-04-17")
        targets = pd.DataFrame({"customer_id": customers, "scoring_date": ["2022-05-01"] * len(phases)})
        orders = pd.DataFrame(
            {
                "customer_id": np.tile(customers, 2),
                "order_id": np.arange(2 * len(phases)),
                "order_date": np.r_[cutoff - pd.to_timedelta(phases + 14, unit="D"),
                                    np.repeat(cutoff.to_datetime64(), len(phases))],
                "product_id": 100,
                "paid_price": 10,
                "loyalty_percent": 0,
                "discount_percent": 0,
            }
        )
        matrix, _ = build_feature_matrix(targets, orders, self.products, ["tempo_cycles"])
        np.testing.assert_array_equal(matrix["p_med"], phases)
        np.testing.assert_array_equal(matrix["p_med_in_lag"], np.isin(phases, [-14, 0]))
        np.testing.assert_array_equal(matrix["p_med_in_win"], np.isin(phases, [1, 20, 21, 70, 71, 89, 90]))
        np.testing.assert_array_equal(matrix["pure_x_in_core"], np.isin(phases, [21, 70]))
        np.testing.assert_array_equal(matrix["pure_x_in_dead"], np.isin(phases, [90, 104]))

    def test_disjoint_from_clean_feature_blocks(self) -> None:
        base = ["rfm", "temporal", "catalog", "pricing_category"]
        for sessions in ("sessions_core", "sessions_rhythm"):
            for catalog in ("catalog_deep", "catalog_deep_num"):
                blocks = [*base, sessions, catalog, "tempo_cycles"]
                with self.subTest(blocks=blocks):
                    matrix, _ = build_feature_matrix(self.targets, self.orders, self.products, blocks)
                    self.assertTrue(matrix.columns.is_unique)
                    self.assertIn("p_med", matrix)


class TestVipChurn(unittest.TestCase):
    def test_feature_formulas_empty_history_and_cutoff(self) -> None:
        scoring = pd.Timestamp("2022-04-01")
        targets = pd.DataFrame({"customer_id": [1, 2, 3], "scoring_date": scoring})
        products = pd.DataFrame({"product_id": [1, 2]})
        cutoff = scoring - pd.Timedelta(days=14)
        orders = pd.DataFrame({
            "customer_id": 1, "order_id": range(7), "product_id": 1,
            "order_date": cutoff - pd.to_timedelta([170, 160, 140, 110, 70, 20, 5], unit="D"),
            "paid_price": [10, 20, 30, 40, 50, 60, 35],
            "loyalty_percent": [4, 5, 6, 7, 10, 9, 3],
            "discount_percent": [10, 20, 30, 40, 50, 60, 70],
        })
        orders = pd.concat([
            orders, orders.iloc[[-1]].assign(product_id=2),
            orders.iloc[[0]].assign(customer_id=2, order_date=cutoff),
        ], ignore_index=True)

        X, _ = build_feature_matrix(targets, orders, products, ["vip_churn"])
        expected = {
            "vip_g_accel_3": 2, "vip_g_accel_3_diff": 20, "vip_g_mean_accel_3": 1.75,
            "vip_g_accel_5": 3, "vip_g_last_div_prev": 15 / 50, "vip_g_last_div_gmed": 15 / 25,
            "vip_g_last2_div_gmed": 32.5 / 25, "vip_rec_div_glast": 5 / 15,
            "vip_rec_div_gmax": 5 / 50, "vip_rec_minus_gmax": -45, "vip_rec_div_gq75": 5 / 37.5,
            "vip_rec_div_glast3": 5 / 40, "vip_rec_minus_glast3": -35, "vip_gap_slope5": 1,
            "vip_frac_gap_inc": 4 / 5, "vip_days_since_max_gap": 20,
            "vip_bgnbd_tx_div_T": 165 / 170, "vip_bgnbd_palive": (165 / 170) ** 6,
            "vip_exp_haz_med": np.exp(-5 / 25), "vip_exp_haz_last3": np.exp(-5 / 40),
            "vip_ord_accel_30": np.nan, "vip_ord_accel_60": 1, "vip_ord_accel_90": 3 / 4,
            "vip_spend_accel_90": 180 / 100, "vip_last_spend_ratio": 1.75, "vip_last_items_ratio": 1.75,
            "vip_loy_drop": -7, "vip_disc_delta": 30, "vip_gmed_lt7": 0, "vip_gmed_lt14_x_accel3": 0,
        }
        self.assertEqual(list(X.columns), list(expected))
        self.assertEqual(X.shape, (3, 30))
        self.assertTrue(X.dtypes.eq(np.dtype("float32")).all())
        np.testing.assert_allclose(X.iloc[0], list(expected.values()), rtol=1e-6)
        self.assertTrue(X.loc[[1, 2], ["vip_g_accel_3", "vip_gap_slope5", "vip_bgnbd_palive"]].isna().all().all())
        self.assertEqual(X.loc[1, "vip_last_spend_ratio"], 1)

        after_cutoff = orders.iloc[[0]].assign(order_date=cutoff + pd.Timedelta(days=1), order_id=99)
        changed, meta = build_feature_matrix(
            targets, pd.concat([after_cutoff, orders], ignore_index=True), products, ["vip_churn"],
        )
        self.assertEqual(meta["audit"]["rows_dropped_future_leak"], 1)
        pd.testing.assert_frame_equal(X, changed)
        empty, _ = build_feature_matrix(targets, orders.iloc[:0], products, ["vip_churn"])
        self.assertEqual(empty.shape, X.shape)
        pd.testing.assert_series_equal(empty.dtypes, X.dtypes)


class TestCategoryCycles(unittest.TestCase):
    def setUp(self) -> None:
        self.targets = pd.DataFrame(
            {"customer_id": [2, 1, 3, 4], "scoring_date": ["2022-05-01"] * 4}
        )
        self.products = pd.DataFrame({
            "product_id": [100, 101, 102, 103],
            "category": ["CLOTHES", "FOOTWEAR", "ACCESSORIES", "HOME"],
            "category2": ["TOPS", "SHOES", "BAGS", "DECOR"],
            "brand": ["A", "B", "C", "D"],
            "gender_product": ["WOMEN"] * 4,
        })
        ages = pd.DataFrame([
            (1, 15, 143, 101),
            (1, 11, 100, 100),
            (1, 16, 29, 101),
            (1, 17, 424, 102),
            (1, 18, 10, 102),
            (1, 12, 0, 100),
            (1, 12, 0, 100),  # Two items in a single category and basket.
            (1, 13, 0, 100),  # A recurring category with multiple baskets on one day.
            (1, 19, -1, 103),  # After the cutoff.
            (2, 20, 180, 101),
            (3, 30, 1, 101),
            (3, 31, 1, 101),
        ], columns=["customer_id", "order_id", "age", "product_id"])
        cutoff = pd.Timestamp("2022-04-17")
        self.orders = ages.assign(
            order_date=cutoff - pd.to_timedelta(ages.pop("age"), unit="D"),
            paid_price=100.0,
            loyalty_percent=0.0,
            discount_percent=0.0,
        )

    def _build(self, orders):
        matrix, meta = build_feature_matrix(self.targets, orders, self.products, ["cat_cycles"])
        return matrix.set_axis(self.targets["customer_id"]), meta

    def test_category_phases_cutoff_and_sparse_histories(self) -> None:
        matrix, meta = self._build(self.orders)
        filtered, _ = self._build(self.orders.loc[self.orders["order_id"].ne(19)])
        empty, _ = self._build(self.orders.iloc[:0])
        pd.testing.assert_frame_equal(matrix, filtered)
        pd.testing.assert_index_equal(matrix.columns, empty.columns)
        self.assertEqual(meta["audit"]["rows_dropped_future_leak"], 1)
        self.assertEqual(matrix.shape, (4, 149))
        self.assertTrue(matrix.dtypes.eq(np.dtype("float32")).all())
        self.assertFalse(np.isinf(matrix.to_numpy()).any())
        expected = {
            "cc_cl_gmed": 50, "cc_cl_rec": 14, "cc_cl_cnt": 3, "cc_cl_pmed": 36,
            "cc_cl_dmed": -50, "cc_cl_p365": 36, "cc_fw_pmed": 71,
            "cc_ac_p2med": 804, "ccu_cl_pmed": 86, "ccu_cl_dmed": -100,
            "cat_n_rep": 3, "cat_closest_pmed": 36, "cat_dom_pmean": 36, "cat_rec_pmed": 36,
            "cat_cnt_core": 1, "cat_min_dist_core": 0, "cat_cnt_in_zone": 2,
            "cat_frac_in_zone": 2 / 3, "cat_wmean_pmed": (36 * 3 + 71 * 2 + 390 * 2) / 7,
            "catu_dom_gmed": 100, "catu_rec_gmed": 100, "catu_cnt_in_zone": 2,
            "last_is_dom_cat": 1, "cat_active_90d": 3, "ov_plus_cat_in_zone": 3,
            "ov_and_cat_zone0": 0,
        }
        for feature, value in expected.items():
            with self.subTest(feature=feature):
                self.assertAlmostEqual(float(matrix.loc[1, feature]), value, delta=1e-5)
        self.assertTrue(np.isnan(matrix.loc[1, "cc_ac_p365"]))
        self.assertTrue(np.isnan(matrix.loc[1, "cc_hm_pmed"]))
        self.assertEqual(matrix.loc[2, "cat_n_rep"], 0)
        self.assertEqual(matrix.loc[2, "cat_active_90d"], 0)
        self.assertEqual(matrix.loc[2, "cat_active_180d"], 1)
        self.assertTrue(np.isnan(matrix.loc[2, "cc_fw_cnt"]))
        self.assertEqual(matrix.loc[2, "ov_and_cat_zone0"], 1)
        self.assertEqual(matrix.loc[4, "last_is_dom_cat"], 0)

    def test_unique_dates_collapse_same_day_baskets(self) -> None:
        matrix, _ = self._build(self.orders)
        without_second_basket, _ = self._build(self.orders.loc[self.orders["order_id"].ne(13)])
        date_cols = matrix.columns.str.startswith(("catu_", "ccu_"))
        pd.testing.assert_frame_equal(matrix.loc[:, date_cols], without_second_basket.loc[:, date_cols])
        self.assertEqual(without_second_basket.loc[1, "cc_cl_pmed"], matrix.loc[1, "ccu_cl_pmed"])
        self.assertNotEqual(matrix.loc[1, "cc_cl_pmed"], matrix.loc[1, "ccu_cl_pmed"])
        self.assertEqual(matrix.loc[1, "cc_fw_pmed"], matrix.loc[1, "ccu_fw_pmed"])
        self.assertEqual(matrix.loc[3, "cc_fw_pmed"], -15)
        self.assertEqual(matrix.loc[3, "cc_fw_dgt0"], 1)
        self.assertTrue(np.isnan(matrix.loc[3, "ccu_fw_pmed"]))
        self.assertEqual(matrix.loc[3, "catu_all_dgt0"], 0)

    def test_disjoint_from_both_t13_stacks(self) -> None:
        for catalog in ("catalog_deep_num", "catalog_deep"):
            blocks = ["rfm", "temporal", "catalog", "sessions_core", "pricing_category", catalog, "tempo_cycles"]
            with self.subTest(catalog=catalog):
                base, _ = build_feature_matrix(self.targets, self.orders, self.products, blocks)
                combined, _ = build_feature_matrix(self.targets, self.orders, self.products, [*blocks, "cat_cycles"])
                pd.testing.assert_frame_equal(base, combined[base.columns])
                self.assertTrue(combined.columns.is_unique)
                self.assertEqual(combined.shape[1] - base.shape[1], 149)

    def test_exact_zone_and_cliff_in_both_cycle_views(self) -> None:
        histories = [[2, 1, 1], [1, 1], [5, 3, 2], [4, 3, 2], [119, 0], [237, 118, 0]]
        targets = pd.DataFrame({
            "customer_id": np.arange(len(histories)), "scoring_date": ["2022-05-01"] * len(histories),
        })
        cutoff = pd.Timestamp("2022-04-17")
        orders = pd.DataFrame([
            (customer, customer * 10 + i, cutoff - pd.Timedelta(days=age))
            for customer, ages in enumerate(histories)
            for i, age in enumerate(ages)
        ], columns=["customer_id", "order_id", "order_date"]).assign(
            product_id=100, paid_price=1.0, loyalty_percent=0.0, discount_percent=0.0,
        )
        matrix, _ = build_feature_matrix(targets, orders, self.products, ["tempo_cycles", "cat_cycles"])
        np.testing.assert_array_equal(matrix["p_med"], [-14.5, -15.0, -14.5, -15.0, 105.0, 104.5])
        np.testing.assert_array_equal(matrix["p_med"], matrix["cc_cl_pmed"])
        np.testing.assert_array_equal(matrix["p_med_in_lag"], [1, 0, 1, 0, 0, 0])
        np.testing.assert_array_equal(matrix["p_med_in_z15"], [1, 0, 1, 0, 0, 1])
        np.testing.assert_array_equal(matrix["d_med_ge1"], [0, 1, 0, 1, 0, 0])
        np.testing.assert_array_equal(matrix["cc_cl_in_zone"], matrix["p_med_in_z15"])
        np.testing.assert_array_equal(matrix["cc_cl_dgt0"], matrix["d_med_ge1"])
        np.testing.assert_array_equal(matrix.loc[2:3, "ccu_cl_pmed"], [-14.5, -15.0])
        np.testing.assert_array_equal(matrix.loc[2:3, "ccu_cl_dgt0"], [0, 1])
        np.testing.assert_array_equal(matrix.loc[2:3, "catu_cnt_in_zone"], [1, 0])


class TestCategorySequence(unittest.TestCase):
    def test_cliff_primary_categories_streaks_and_cutoff(self) -> None:
        targets = pd.DataFrame({"customer_id": [1, 2, 3, 4, 5, 6], "scoring_date": ["2022-05-01"] * 6})
        products = pd.DataFrame({
            "product_id": [100, 101, 102], "category": ["CLOTHES", "FOOTWEAR", "ACCESSORIES"],
            "category2": ["TOPS", "SHOES", "BAGS"], "brand": ["A", "B", "C"],
            "gender_product": ["WOMEN", "WOMEN", "WOMEN"],
        })
        purchase_history = [
            (1, [27, 14, 0], [100, 100, 100]),
            (2, [28, 14, 0], [100, 100, 100]),
            (3, [100, 60, 30, 20, 7, 0], [102, 100, 101, 100, 100, 100]),
            (4, [0], [102]),
            (6, [32, 16, 0], [100, 100, 101]),
        ]
        records = [
            (customer, 10 * customer + i, age, product)
            for customer, ages, categories in purchase_history
            for i, (age, product) in enumerate(zip(ages, categories))
        ]
        records += [
            (1, 10, 27, 101),  # A lexical tie selects CLOTHES.
            (3, 32, 30, 101), (3, 32, 30, 102),  # Majority overrides the lexical order.
            (3, 35, 0, 100), (3, 35, 0, 102),
            (3, 36, -1, 102),  # A post-cutoff category switch.
        ]
        items = pd.DataFrame(records, columns=["customer_id", "order_id", "age", "product_id"])
        cutoff = pd.Timestamp("2022-04-17")
        items = items.assign(
            order_date=cutoff - pd.to_timedelta(items.pop("age"), unit="D"),
            paid_price=100.0, loyalty_percent=0.0, discount_percent=0.0,
        )
        matrix, meta = build_feature_matrix(targets, items, products, ["cat_seq"])
        safe, _ = build_feature_matrix(targets, items.loc[items["order_id"].ne(36)], products, ["cat_seq"])
        empty, _ = build_feature_matrix(targets, items.iloc[:0], products, ["cat_seq"])
        pd.testing.assert_frame_equal(matrix, safe)
        pd.testing.assert_index_equal(matrix.columns, empty.columns)
        self.assertEqual(meta["audit"]["rows_dropped_future_leak"], 1)
        self.assertEqual(matrix.shape, (6, 103))
        self.assertTrue(matrix.dtypes.eq(np.dtype("float32")).all())
        values = matrix.set_axis(targets["customer_id"])
        np.testing.assert_array_equal(values.loc[[1, 2], "ov_gmed_minus_14"], [-0.5, 0])
        np.testing.assert_array_equal(values.loc[[1, 2], "ov_gmed_ge14"], [0, 1])
        np.testing.assert_array_equal(values.loc[[1, 2], "ov_active_z15"], [0, 1])
        np.testing.assert_array_equal(values["last_cat_streak_len"], [3, 3, 3, 1, 0, 1])
        np.testing.assert_array_equal(values.loc[3, ["c0_eq_c1", "c1_eq_c2", "c2_eq_c3", "c0_eq_c2"]], [1, 1, 0, 1])
        self.assertEqual(values.loc[3, "cat_switch_cnt"], 3)
        self.assertAlmostEqual(values.loc[3, "cat_switch_rate"], 3 / 5)
        self.assertEqual(values.loc[3, "cat_switch_rate_last5"], 0.5)
        self.assertEqual(values.loc[3, "n_cat_runs"], 4)
        self.assertEqual(values.loc[3, "max_cat_run_len"], 3)
        np.testing.assert_array_equal(values.loc[3, ["ncat_last3", "ncat_last5", "ncat_last10"]], [1, 2, 3])
        self.assertEqual(values.loc[3, "brand_streak"], 3)
        self.assertEqual(values.loc[4, "c0_eq_c1"], 0)
        self.assertTrue(np.isnan(values.loc[4, "lc_pmed"]))
        self.assertEqual(values.loc[6, "dom_rec_diff"], 16)
        self.assertEqual(values.loc[6, "ov_active_x_last_sw"], 1)
        self.assertEqual(values.loc[6, "brand_last_sw"], 1)

        clean = ["rfm", "temporal", "catalog", "sessions_core", "pricing_category", "tempo_cycles", "cat_cycles"]
        for stack in (clean, [*clean[:5], "catalog_cats", *clean[5:]]):
            combined, _ = build_feature_matrix(targets, items, products, [*stack, "cat_seq"])
            self.assertTrue(combined.columns.is_unique)
            pd.testing.assert_frame_equal(combined[matrix.columns], matrix)

    def test_deep_sequence_positions_primary_cycles_and_sharp_boundaries(self) -> None:
        histories = [
            ([119, 102, 85, 68, 51, 34, 17, 0], [0, 0, 1, 1, 1, 2, 2, 2]),
            ([29, 15], [0, 0]), ([119, 0], [0, 0]),
            ([118, 0], [0, 0]), ([44, 30, 15], [0, 0, 0]),
        ]
        dates = pd.DataFrame({"customer_id": range(5), "scoring_date": ["2022-05-01"] * 5})
        products = pd.DataFrame({
            "product_id": [0, 1, 2], "category": ["CLOTHES", "FOOTWEAR", "ACCESSORIES"],
            "brand": ["A", "B", "C"],
        })
        orders = pd.DataFrame([
            (customer, customer * 10 + pos, pd.Timestamp("2022-04-17") - pd.Timedelta(days=age), product)
            for customer, (ages, cats) in enumerate(histories)
            for pos, (age, product) in enumerate(zip(ages, cats))
        ], columns=["customer_id", "order_id", "order_date", "product_id"]).assign(
            paid_price=10., loyalty_percent=0., discount_percent=0.,
        )
        # A minority item creates a category occurrence without changing the basket's primary category.
        items = orders.loc[orders["order_id"].eq(7)].assign(product_id=0)
        orders = pd.concat([orders, items, orders.loc[orders["order_id"].eq(7)]], ignore_index=True)
        matrix, _ = build_feature_matrix(dates, orders, products, ["cat_seq"])
        expected_new = (
            "ov_eb3 ov_eb4 ov_eb5 ov_eb6 ov_fb0 ov_fb1 ov_fb2 ov_fb3 ov_c0_eq_c3 ov_c0_eq_c4 "
            "ov_c1_eq_c3 ov_c1_eq_c4 ov_c2_eq_c4 ov_f0_eq_c0 ov_ncat_last4 ov_ncat_first2 "
            "ov_ncat_first3 ov_ncat_first4 ov_head_run ov_second_run ov_prev_tail_run ov_same_fh ov_same_sh "
            "ov_same_half_diff ov_mid_gap_same ov_mid_gap_rev ov_mid_gap_ord ov_g_first ov_g_ratio_lf "
            "ov_ugmed ov_upmed ov_ugmed_ge14 ov_u_active ov_pmed_le_m15 ov_pmed_ge_105 "
            "ov_pmed_in_100_105 ov_pmed_in_m15_m12 prim_n_rep prim_cnt_act prim_cnt_core "
            "prim_cnt_deadlag prim_min_pmed prim_max_pmed"
        ).split()
        self.assertEqual(set(matrix.columns[39:82]), set(expected_new))
        row = matrix.iloc[0]
        np.testing.assert_array_equal(
            row[["ov_eb3", "ov_eb4", "ov_eb5", "ov_eb6", "ov_fb0", "ov_fb1", "ov_fb2", "ov_fb3"]],
            [1, 1, 0, 1, 1, 0, 1, 1],
        )
        np.testing.assert_array_equal(row[["ov_head_run", "ov_second_run", "ov_prev_tail_run"]], [2, 3, 3])
        np.testing.assert_allclose(row[["ov_same_fh", "ov_same_sh", "ov_same_half_diff"]], [2 / 3, 2 / 3, 0])
        np.testing.assert_array_equal(row[["ov_mid_gap_ord", "ov_mid_gap_rev", "ov_mid_gap_same", "ov_g_first"]], [7, 0, 1, 17])
        np.testing.assert_array_equal(row[["prim_n_rep", "prim_cnt_act", "prim_min_pmed", "prim_max_pmed"]], [3, 1, -99, 3])
        np.testing.assert_array_equal(matrix["ov_pmed_le_m15"], [0, 1, 0, 0, 0])
        np.testing.assert_array_equal(matrix["ov_pmed_ge_105"], [0, 0, 1, 0, 0])
        np.testing.assert_array_equal(matrix["ov_pmed_in_100_105"], [0, 0, 0, 1, 0])
        np.testing.assert_array_equal(matrix["ov_pmed_in_m15_m12"], [0, 0, 0, 0, 1])

    def test_round6_diversity_partitions_run_positions_and_regimes(self) -> None:
        histories = [
            ([80, 60, 40, 20, 0], [0, 1, 0, 0, 1]),
            ([80, 60, 40, 20, 0], [0, 0, 1, 2, 2]),
            ([80, 60, 40, 20, 0], [0, 0, 0, 1, 2]),
            ([52, 39, 26, 13, 0], [0, 1, 0, 0, 1]),
            ([0], [1]),
            ([], []),
            ([0, 0], [0, 1]),
        ]
        targets = pd.DataFrame({"customer_id": range(len(histories)), "scoring_date": "2022-05-01"})
        products = pd.DataFrame({
            "product_id": [0, 1, 2], "category": ["CLOTHES", "FOOTWEAR", "ACCESSORIES"],
            "brand": ["A", "B", "C"],
        })
        orders = pd.DataFrame([
            (customer, customer * 10 + pos, pd.Timestamp("2022-04-17") - pd.Timedelta(days=age), product)
            for customer, (ages, cats) in enumerate(histories)
            for pos, (age, product) in enumerate(zip(ages, cats))
        ], columns=["customer_id", "order_id", "order_date", "product_id"]).assign(
            paid_price=10.0, loyalty_percent=0.0, discount_percent=0.0,
        )
        matrix, _ = build_feature_matrix(targets, orders, products, ["cat_seq"])
        expected = {
            "ov_ncat_last2": [2, 1, 2, 2, 1, 0, 2],
            "ov_ncat_before_last3": [2, 1, 1, 2, 0, 0, 0],
            "ov_ncat_before_last2": [2, 2, 1, 2, 0, 0, 0],
            "ov_ncat_mid": [2, 3, 2, 2, 0, 0, 0],
            "ov_n_cats_ge2": [2, 2, 1, 2, 0, 0, 0],
            "ov_n_cats_ge3": [1, 0, 1, 1, 0, 0, 0],
            "ov_dom_cat_cnt": [3, 2, 3, 3, 1, 0, 1],
            "ov_second_cat_cnt": [2, 2, 1, 2, 0, 0, 1],
            "ov_min_cat_cnt": [2, 1, 1, 2, 1, 0, 1],
            "ov_last_cat_cnt": [2, 2, 1, 2, 1, 0, 1],
            "ov_first_cat_cnt": [3, 2, 3, 3, 1, 0, 1],
            "ov_first_is_dom": [1, 0, 1, 1, 1, 0, 1],
            "ov_max_run_at_head": [0, 0, 1, 0, 1, 0, 0],
            "ov_max_run_dist_tail": [1, 0, 2, 1, 0, 0, 0],
            "ov_p_div_g": [0.3, 0.3, 0.3, -1 / 13, np.nan, np.nan, -14],
            "ov_abs_p45": [39, 39, 39, 46, np.nan, np.nan, 59],
            "ov_n5_2_2_act": [1, 0, 0, 0, 0, 0, 0],
            "ov_last3_eq3_act": [0, 0, 1, 0, 0, 0, 0],
            "ov_b3_is1_last3_2_act": [0, 1, 0, 0, 0, 0, 0],
        }
        self.assertTrue(matrix.columns.is_unique)
        pd.testing.assert_frame_equal(matrix.iloc[:, 82:101], pd.DataFrame(expected, dtype=np.float32))

    def test_exact_wave_gate_separates_four_and_five_order_histories(self) -> None:
        histories = [
            (14, [0, 1, 1, 1]), (14, [0, 1, 2, 2, 2]), (14, [0, 0, 0, 0]),
            (14, [0, 1, 2]), (14, [0, 1]), (13, [0, 1, 1, 1]),
        ]
        targets = pd.DataFrame({"customer_id": range(len(histories)), "scoring_date": "2022-05-01"})
        products = pd.DataFrame({
            "product_id": [0, 1, 2], "category": ["CLOTHES", "FOOTWEAR", "ACCESSORIES"],
            "brand": ["A", "B", "C"],
        })
        orders = pd.DataFrame([
            (customer, customer * 10 + pos, pd.Timestamp("2022-04-17") - pd.Timedelta(days=gap * (len(cats) - pos - 1)), item)
            for customer, (gap, cats) in enumerate(histories)
            for pos, item in enumerate(cats)
        ], columns=["customer_id", "order_id", "order_date", "product_id"]).assign(
            paid_price=10.0, loyalty_percent=0.0, discount_percent=0.0,
        )
        matrix, _ = build_feature_matrix(targets, orders, products, ["cat_seq"])
        self.assertEqual(matrix.columns[-2:].tolist(), ["ov_wave_on_exact", "ov_n4_multi_act"])
        np.testing.assert_array_equal(matrix["ov_wave_on_exact"], [0, 1, 1, 1, 1, 0])
        np.testing.assert_array_equal(matrix["ov_n4_multi_act"], [1, 0, 0, 0, 0, 0])


class TestPricingCategory(unittest.TestCase):
    def test_pricing_features_and_cohort_isolation(self) -> None:
        targets = pd.DataFrame(
            {
                "customer_id": [50, 10, 20, 30],
                "scoring_date": ["2022-05-01", "2022-04-01", "2022-04-01", "2022-04-01"],
            }
        )
        products = pd.DataFrame(
            {
                "product_id": [100, 101],
                "category": ["CLOTHES", "FOOTWEAR"],
                "category2": ["TOPS", "SHOES"],
            }
        )
        orders = pd.DataFrame(
            [
                (10, 10, "2021-12-01", 100, 40.0, 5.0, 0.0),
                (10, 11, "2022-02-01", 100, 20.0, 10.0, 0.0),
                (10, 12, "2022-03-01", 100, 60.0, 20.0, 40.0),
                (10, 13, "2022-03-18", 100, 100.0, 25.0, 50.0),
                (10, 13, "2022-03-18", 101, 80.0, 5.0, 0.0),
                (10, 14, "2022-03-19", 100, 10000.0, 56.0, 0.0),  # After the April cutoff.
                (20, 20, "2022-02-14", 100, 120.0, 0.0, 99.0),
                (50, 50, "2022-01-05", 100, 200.0, 0.0, 0.0),
                (50, 51, "2022-03-05", 100, 300.0, 0.0, 0.0),
            ],
            columns=[
                "customer_id", "order_id", "order_date", "product_id", "paid_price",
                "loyalty_percent", "discount_percent",
            ],
        )
        blocks = ["pricing_category"]
        result, meta = build_feature_matrix(targets, orders, products, block_names=blocks)
        self.assertEqual(meta["audit"]["rows_dropped_future_leak"], 1)
        without_future, _ = build_feature_matrix(
            targets, orders.loc[orders["order_id"] != 14], products, block_names=blocks
        )
        pd.testing.assert_frame_equal(result, without_future)
        self.assertEqual(result.shape, (4, 28))
        self.assertFalse(np.isinf(result.to_numpy()).any())
        slugs = ("accessories", "clothes", "food", "footwear", "home", "perfume_beauty", "toys")
        category_columns = {
            f"cat_{prefix}_{slug}" for prefix in ("item_share", "recency") for slug in slugs
        }
        self.assertTrue(category_columns.issubset(result.columns))

        # May orders here precede the April cutoff and share the same category2.
        # An earlier-date filter alone would still let May prices affect April's median.
        changed_orders = orders.copy()
        changed_orders.loc[changed_orders["order_id"] == 50, "paid_price"] = 4000.0
        changed, _ = build_feature_matrix(targets, changed_orders, products, block_names=blocks)
        result = result.set_axis(targets["customer_id"])
        changed = changed.set_axis(targets["customer_id"])
        relative_columns = ["rel_price_cat2_mean", "rel_price_cat2_std", "rel_price_cat2_last_order"]
        pd.testing.assert_frame_equal(
            result.loc[[10, 20, 30], relative_columns],
            changed.loc[[10, 20, 30], relative_columns],
            check_exact=True,
        )
        self.assertNotEqual(result.loc[50, relative_columns[-1]], changed.loc[50, relative_columns[-1]])

        # Only the April cohort's TOPS prices contribute to its median of 60.
        item_ratios = np.array([40, 20, 60, 100, 80]) / np.array([60.001] * 4 + [80.001])
        expected = {
            "cat_item_share_clothes": 4 / 5,
            "cat_item_share_footwear": 1 / 5,
            "cat_item_share_toys": 0,
            "cat_recency_clothes": 0,
            "cat_recency_footwear": 0,
            "mean_full_price": 88,
            "effective_discount_rate": 1 - 300 / (440 + 1e-5),
            "rel_price_cat2_mean": item_ratios.mean(),
            "rel_price_cat2_std": item_ratios.std(ddof=1),
            "rel_price_cat2_last_order": item_ratios[-2:].mean(),
            "loyalty_mean_90d": 15,
            "loyalty_trend_90_365": 2.5,
            "loyalty_ge15_order_share": 0.5,
            "days_since_last_loyalty_order": 0,
            "heavy_discount_share_30": 2 / 5,
            "discount_mean_90d": 22.5,
            "discount_trend_90_365": 4.5,
            "aov_last3_over_all": 52 / 45,
            "items_last3_over_all": 16 / 15,
        }
        for name, value in expected.items():
            with self.subTest(feature=name):
                self.assertAlmostEqual(float(result.loc[10, name]), value, places=6)
        self.assertEqual(result.loc[20, "mean_full_price"], 2400.0)
        self.assertTrue(np.isnan(result.loc[10, "cat_recency_toys"]))
        self.assertTrue(np.isnan(result.loc[20, "days_since_last_loyalty_order"]))
        self.assertTrue(np.isnan(result.loc[30, "mean_full_price"]))


class TestCohortNorm(unittest.TestCase):
    def test_rfm_ranks_are_isolated_by_scoring_date(self) -> None:
        targets = pd.DataFrame(
            {
                "customer_id": [5, 2, 4, 1, 3],
                "scoring_date": ["2022-02-01", "2022-01-01", "2022-02-01", "2022-01-01", "2022-01-01"],
            }
        )
        orders = pd.DataFrame(
            [
                (1, 10, "2021-12-18", 100.0),
                (1, 11, "2021-11-14", 60.0),
                (2, 20, "2021-12-08", 30.0),
                (3, 30, "2021-12-08", 90.0),
                (4, 40, "2022-01-08", 20.0),
                (5, 50, "2022-01-17", 80.0),
            ],
            columns=["customer_id", "order_id", "order_date", "paid_price"],
        ).assign(product_id=100, discount_percent=20.0, loyalty_percent=5.0)
        products = pd.DataFrame({"product_id": [100]})
        result, _ = build_feature_matrix(targets, orders, products, block_names=["cohort_norm"])
        rfm, _ = build_feature_matrix(targets, orders, products, block_names=["rfm"])
        source_columns = [
            "recency_days", "orders_30d", "orders_90d", "orders_365d", "spend_30d", "spend_365d",
            "decay_orders_hl30", "decay_orders_hl90", "decay_orders_hl180",
            "mean_item_price", "mean_discount", "mean_loyalty",
        ]
        expected = rfm[source_columns].groupby(targets["scoring_date"]).rank(pct=True)
        expected = expected.add_prefix("cohort_rank_").astype(np.float32)
        self.assertEqual(result.shape, (5, 12))
        pd.testing.assert_frame_equal(result[expected.columns], expected, check_exact=True)

        changed_orders = orders.copy()
        changed_orders.loc[changed_orders["customer_id"] == 4, ["order_date", "paid_price"]] = (
            "2022-01-18", 4000.0
        )
        changed, _ = build_feature_matrix(targets, changed_orders, products, block_names=["cohort_norm"])
        january = targets["scoring_date"].eq("2022-01-01")
        pd.testing.assert_frame_equal(result.loc[january], changed.loc[january], check_exact=True)
        self.assertNotEqual(result.loc[2, "cohort_rank_recency_days"], changed.loc[2, "cohort_rank_recency_days"])
        self.assertNotEqual(result.loc[2, "cohort_rank_mean_item_price"], changed.loc[2, "cohort_rank_mean_item_price"])


class TestCatalogDeep(unittest.TestCase):
    def setUp(self) -> None:
        self.targets = pd.DataFrame(
            {
                "customer_id": [4, 2, 1, 3, 5],
                "scoring_date": ["2022-05-01", "2022-04-01", "2022-04-01", "2022-04-01", "2022-05-01"],
            }
        )
        self.products = pd.DataFrame(
            {
                "product_id": [100, 101, 102, 103, 104],
                "brand": ["BRAND_SHARED", "BRAND_NEW", "BRAND_Z", "BRAND_Y", "BRAND_OTHER"],
                "category2": ["TOPS", "SHOES", "HATS", "HATS", "OTHER"],
                "category": ["CLOTHES", "FOOTWEAR", "ACCESSORIES", "ACCESSORIES", "CLOTHES"],
                "gender_product": ["WOMEN", "MEN", "WOMEN", "MEN", "MEN"],
            }
        )
        self.orders = pd.DataFrame(
            [
                (1, 10, "2021-12-18", 100),  # Exactly 90 days before cutoff, repeats after 21 days.
                (1, 11, "2022-01-08", 101),  # Follow-up within 90 days of cutoff, ineligible as a label.
                (1, 12, "2022-03-10", 102),
                (1, 12, "2022-03-10", 103),
                (2, 20, "2021-12-17", 104),  # Eligible without a follow-up.
                (3, 30, "2021-12-01", 104),  # Eligible with a follow-up after 104 days.
                (3, 31, "2022-03-15", 104),
                (4, 40, "2022-01-01", 100),
                (5, 50, "2022-01-10", 104),
            ],
            columns=["customer_id", "order_id", "order_date", "product_id"],
        ).assign(paid_price=10.0, discount_percent=0.0, loyalty_percent=0.0)

    def test_numeric_block_contains_only_the_thirteen_catalog_statistics(self) -> None:
        full, _ = build_feature_matrix(self.targets, self.orders, self.products, block_names=["catalog_deep"])
        numeric, _ = build_feature_matrix(self.targets, self.orders, self.products, block_names=["catalog_deep_num"])
        self.assertEqual(numeric.shape, (len(self.targets), 13))
        pd.testing.assert_frame_equal(numeric, full.select_dtypes("number"), check_exact=True)

    def test_catalog_cats_contains_only_customer_local_string_categories(self) -> None:
        matrix, _ = build_feature_matrix(self.targets, self.orders, self.products, ["catalog_cats"])
        self.assertEqual(list(matrix.columns), [
            "top1_brand", "top1_category", "top1_category2", "top1_gender_product",
            "last_brand", "last_category2",
        ])
        self.assertTrue(all(isinstance(dtype, pd.CategoricalDtype) for dtype in matrix.dtypes))
        self.assertTrue(all(isinstance(value, str) for col in matrix for value in matrix[col].cat.categories))
        self.assertEqual(matrix.select_dtypes("number").shape[1], 0)
        self.assertEqual(matrix.loc[2, "top1_category"], "ACCESSORIES")
        self.assertEqual(matrix.loc[2, "top1_gender_product"], "MEN")
        self.assertEqual(matrix.loc[2, "last_brand"], "BRAND_Y")
        self.assertEqual(matrix.loc[2, "last_category2"], "HATS")
        changed = self.orders.copy()
        changed.loc[changed["customer_id"].ne(1), "product_id"] = 102
        rebuilt, _ = build_feature_matrix(self.targets, changed, self.products, ["catalog_cats"])
        pd.testing.assert_series_equal(matrix.loc[2], rebuilt.loc[2])

    def test_catalog_history_and_popularity_are_cohort_local(self) -> None:
        blocks = ["catalog_deep"]
        result, _ = build_feature_matrix(self.targets, self.orders, self.products, block_names=blocks)
        additions = pd.DataFrame(
            [(4, 41, "2022-03-01", 100), (5, 51, "2022-04-10", 100)],
            columns=["customer_id", "order_id", "order_date", "product_id"],
        ).assign(paid_price=10.0, discount_percent=0.0, loyalty_percent=0.0)
        changed_orders = pd.concat([self.orders, additions], ignore_index=True)
        changed, _ = build_feature_matrix(self.targets, changed_orders, self.products, block_names=blocks)
        april = self.targets["scoring_date"].eq("2022-04-01")
        aggregate_columns = result.filter(regex=r"^(cat2_hist_|brand_hist_|brand_pop_|brand_momentum_|cat2_pop_)").columns
        pd.testing.assert_frame_equal(
            result.loc[april, aggregate_columns], changed.loc[april, aggregate_columns], check_exact=True
        )
        self.assertNotEqual(result.loc[0, "cat2_hist_rep90_mean"], changed.loc[0, "cat2_hist_rep90_mean"])
        self.assertNotEqual(result.loc[0, "brand_pop_log_mean"], changed.loc[0, "brand_pop_log_mean"])

    def test_catalog_labels_require_complete_windows_and_exclude_post_cutoff_orders(self) -> None:
        blocks = ["catalog_deep"]
        expected, _ = build_feature_matrix(self.targets, self.orders, self.products, block_names=blocks)
        post_cutoff = self.orders.loc[self.orders["order_id"].eq(20)].assign(
            order_id=21, order_date="2022-03-19", product_id=100
        )
        orders = pd.concat([self.orders, post_cutoff], ignore_index=True)
        result, meta = build_feature_matrix(self.targets, orders, self.products, block_names=blocks)
        self.assertEqual(meta["audit"]["rows_dropped_future_leak"], 1)
        pd.testing.assert_frame_equal(result, expected, check_exact=True)
        self.assertEqual(result.shape, (5, 19))
        empty, _ = build_feature_matrix(self.targets, orders.iloc[:0], self.products, block_names=blocks)
        pd.testing.assert_index_equal(empty.columns, result.columns)
        pd.testing.assert_index_equal(
            empty.select_dtypes("category").columns, result.select_dtypes("category").columns
        )
        self.assertTrue(empty.isna().all().all())

        values = result.set_axis(self.targets["customer_id"])
        p0, g0 = 1 / 3, (21 + 104) / 2
        cat2_rate = (1 + 30 * p0) / 31
        brand_rate = (1 + 50 * p0) / 51
        cat2_gap = (21 + 30 * g0) / 31
        brand_gap = (21 + 50 * g0) / 51
        expected_values = {
            "cat2_hist_rep90_mean": (cat2_rate + 3 * p0) / 4,
            "cat2_hist_rep90_max": cat2_rate,
            "cat2_hist_rep90_last_order": p0,
            "cat2_hist_next_gap_mean": (cat2_gap + 3 * g0) / 4,
            "brand_hist_rep90_mean": (brand_rate + 3 * p0) / 4,
            "brand_hist_rep90_last_order": p0,
            "brand_hist_next_gap_mean": (brand_gap + 3 * g0) / 4,
            "brand_pop_log_last_order": np.log1p(1),
            "brand_momentum_60d_mean": 0.5,
            "brand_momentum_60d_last_order": 1.0,
        }
        for column, value in expected_values.items():
            with self.subTest(feature=column):
                self.assertAlmostEqual(float(values.loc[1, column]), value, delta=2e-6)
        self.assertAlmostEqual(float(values.loc[2, "brand_pop_log_mean"]), np.log1p(2))

        categories = {
            "top1_brand": "BRAND_NEW",
            "last_brand": "BRAND_Y",
            "top1_category2": "HATS",
            "last_category2": "HATS",
            "last_category": "ACCESSORIES",
            "last_gender_product": "MEN",
        }
        for column, value in categories.items():
            self.assertIsInstance(values[column].dtype, pd.CategoricalDtype)
            self.assertEqual(values.loc[1, column], value)


class TestInFoldCatalog(unittest.TestCase):
    def test_catalog_target_encoding_and_embeddings_respect_split_boundaries(self) -> None:
        targets = pd.DataFrame({
            "customer_id": np.arange(24),
            "scoring_date": ["2022-01-01"] * 10 + ["2022-02-01"] * 10 + ["2022-01-01"] * 4,
            "target": np.arange(24) % 2,
        })
        products = pd.DataFrame({
            "product_id": [0, 1, 2],
            "brand": ["brand one", "brand two", "unseen brand"],
            "category2": ["category one", "category two", "unseen category"],
        })
        items = pd.DataFrame({
            "customer_id": np.arange(24),
            "order_id": np.arange(24),
            "order_date": "2021-12-10",
            "product_id": [*([0, 1] * 10), 0, 2, 1, 2],
            "paid_price": 10.0,
            "discount_percent": 0.0,
            "loyalty_percent": 0.0,
        })
        train, valid, test = targets.iloc[:20], targets.iloc[20:22], targets.iloc[22:]
        labels = train["target"].to_numpy()
        transformer = InFoldCatalogTransformer(targets, items, products)
        tr, va, te = transformer.build_fold(train.customer_id, labels, valid.customer_id, test.customer_id)
        for frame, split in ((tr, train), (va, valid), (te, test)):
            self.assertEqual(frame.shape, (len(split), 32))
            pd.testing.assert_index_equal(frame.index, pd.Index(split.customer_id))
            self.assertTrue(np.isfinite(frame.to_numpy()).all())
        self.assertEqual(tr.filter(like="svd_category2_").shape[1], 12)
        self.assertEqual(tr.filter(like="svd_brand_").shape[1], 16)
        self.assertTrue((va.loc[21].filter(like="svd_") == 0).all())
        self.assertTrue((va.loc[21].filter(like="te_") == labels.mean()).all())
        self.assertGreater(np.abs(va.loc[20].filter(like="svd_")).sum(), 0)

        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        for fit_idx, held_idx in splitter.split(labels, labels):
            for row in held_idx:
                same_token = labels[fit_idx] == labels[row]
                y_cat = labels[fit_idx][same_token]
                expected = (y_cat.sum() + 50 * labels[fit_idx].mean()) / (len(y_cat) + 50)
                self.assertAlmostEqual(float(tr.loc[row, "te_top1_brand"]), expected)

        held_targets = targets.copy()
        held_targets.loc[20:, "target"] = 1 - held_targets.loc[20:, "target"]
        changed_targets = InFoldCatalogTransformer(held_targets, items, products)
        for before, after in zip((tr, va, te), changed_targets.build_fold(
            train.customer_id, labels, valid.customer_id, test.customer_id
        )):
            pd.testing.assert_frame_equal(before, after, check_exact=True)

        # Later training orders cannot influence the shared SVD basis used for January.
        later = items.iloc[10:20].assign(order_date="2022-01-10", order_id=np.arange(30, 40), product_id=2)
        extra = InFoldCatalogTransformer(targets, pd.concat([items, later], ignore_index=True), products)
        _, changed_va = extra.build_fold(train.customer_id, labels, valid.customer_id)
        pd.testing.assert_frame_equal(
            va.filter(like="svd_"), changed_va.filter(like="svd_"), check_exact=True
        )


class TestInFoldCategoryPair(unittest.TestCase):
    def setUp(self) -> None:
        self.targets = pd.DataFrame({
            "customer_id": np.arange(34),
            "scoring_date": pd.to_datetime(
                np.repeat(["2022-01-01", "2022-02-01", "2022-03-01", "2022-04-01"], [10, 10, 10, 4])
            ),
            "target": np.arange(34) % 2,
        })
        self.products = pd.DataFrame({
            "product_id": [0, 1], "category": ["CLOTHES", "FOOTWEAR"],
            "brand": ["A", "B"], "category2": ["TOPS", "SHOES"],
        })
        orders = [
            (row.customer_id, 10 * row.customer_id, row.scoring_date - pd.Timedelta(days=14), 0)
            for row in self.targets.itertuples(index=False)
        ]
        for row in self.targets.iloc[1::3].itertuples(index=False):
            orders.extend([
                (row.customer_id, 10 * row.customer_id + 1, row.scoring_date - pd.Timedelta(days=34), 0),
                (row.customer_id, 10 * row.customer_id + 2, row.scoring_date - pd.Timedelta(days=43), 1),
            ])
        self.orders = pd.DataFrame(
            orders, columns=["customer_id", "order_id", "order_date", "product_id"]
        ).assign(paid_price=10.0, loyalty_percent=0.0, discount_percent=0.0)
        small_model = patch.dict(
            "src.features._infold_trees._MODEL_PARAMS", {"n_estimators": 8, "min_child_samples": 2, "n_jobs": 1},
        )
        self.addCleanup(small_model.stop)
        small_model.start()

    def _split(self):
        train = self.targets.iloc[:24]
        return train.customer_id, train.target.to_numpy(), self.targets.customer_id.iloc[24:30], self.targets.customer_id.iloc[30:]

    def _transformer(self, targets=None, orders=None, *, full=False, cache_dir=None):
        return InFoldCategoryPairTransformer(
            self.targets if targets is None else targets,
            self.orders if orders is None else orders, self.products,
            include_pass2=full, include_extra_families=full, n_estimators_override=4, cache_dir=cache_dir,
        )

    def _basket_transformer(self, targets=None, orders=None, cache_dir=None, *, full=False):
        return InFoldBasketSequenceTransformer(
            self.targets if targets is None else targets,
            self.orders if orders is None else orders, self.products,
            n_estimators_override=4, cache_dir=cache_dir, include_pass2=full, include_extra_families=full,
        )

    def test_pair_cutoff_features_and_customer_grouped_inner_folds(self) -> None:
        transformer = self._transformer()
        table = transformer.pair_table
        self.assertEqual(set(table), set(
            "cnt ucnt rec first gmed gmean gstd glast g365 sp_sum ni_sum ugmed pmed dmed upmed udmed "
            "pmean p365 p2med dist45 dist_core in_z15 u_in_z15 in_core in_dead in_lag15 "
            "dge1 udge1 cat_code gmin gmax gq25 gq75 gnz pnz ord90 ord180 ord365 dec90 dec180 "
            "loy_mean loy_last disc_mean disc_last n_brands n_cat2 gmed_ge14 gmed_is_half g_cv g_trend "
            "aov items_per_ord brand_div cat2_div c_prim_cnt c_n_since_last c_prim_last3 c_prim_last4 "
            "c_prim_last5 c_max_run is_last_primary c_end_streak ov_nord ov_ncat ov_rec ov_gmed ov_pmed "
            "ov_gmed_ge14 ov_active ov_last_sw1 ov_sw_rate ov_streak ov_streak_ge3 "
            "ov_c0_eq_c1 ov_c1_eq_c2 ov_c2_eq_c3 cnt_share item_share spend_share cnt_eq_nord rec_diff "
            "pmed_minus_ov c_prim_rec c_prim_gmed c_prim_pmed c_prim_in_z15 c_prim_in_core c_prim_in_deadlag "
            "c_first_ord_idx c_mean_pos_frac c_is_first_primary c_head_streak c_in_fh_cnt c_in_sh_cnt c_fh_share "
            "ov_eb3 ov_eb4 ov_fb0 ov_c0_eq_c3 ov_ncat_last3 ov_ncat_last4 ov_head_run ov_second_run "
            "ov_same_fh ov_same_half_diff ov_u_active ov_ncat_first2 ov_ncat_before_last3 ov_n_cats_ge2 "
            "ov_last_cat_cnt ov_max_run_at_head ov_p_div_g ov_n5_2_2_act c_cnt_first2 c_cnt_before_last3 "
            "c_prim_rank c_is_dom_prim c_is_max_run_cat c_p_div_g c_prim_abs_p45 "
            "ov_last3_eq3_act ov_b3_is1_last3_2_act ov_dom_cat_cnt ov_second_cat_cnt ov_min_cat_cnt "
            "ov_n_cats_ge3 ov_max_run_dist_tail ov_abs_p45 ov_ncat_last2 ov_wave_on_exact ov_n4_multi_act".split()
        ))
        self.assertEqual(table.shape[1], 131)
        self.assertTrue(table.dtypes.eq(np.dtype("float32")).all())
        lean = ["ov_ncat_first2", "ov_ncat_before_last3", "ov_n_cats_ge2", "ov_last_cat_cnt",
                "ov_max_run_at_head", "ov_p_div_g", "ov_n5_2_2_act", "ov_last3_eq3_act",
                "ov_b3_is1_last3_2_act", "ov_dom_cat_cnt", "ov_second_cat_cnt", "ov_min_cat_cnt",
                "ov_n_cats_ge3", "ov_max_run_dist_tail", "ov_abs_p45", "ov_ncat_last2",
                "ov_wave_on_exact", "ov_n4_multi_act"]
        seq, _ = build_feature_matrix(self.targets, self.orders, self.products, ["cat_seq"])
        pd.testing.assert_frame_equal(
            table[lean].droplevel("category"), seq[lean].set_axis(self.targets.customer_id)
            .loc[table.index.get_level_values("customer_id")],
        )
        np.testing.assert_allclose(
            table.loc[(1, "CLOTHES"), ["cnt", "ucnt", "rec", "gmed", "ov_nord", "ov_ncat", "ov_rec", "cnt_share", "rec_diff"]],
            [2, 2, 14, 20, 3, 2, 14, 2 / 3, 0],
        )
        added = ["c_cnt_first2", "c_cnt_before_last3", "c_prim_rank", "c_is_dom_prim", "c_is_max_run_cat", "c_p_div_g", "c_prim_abs_p45"]
        np.testing.assert_allclose(table.loc[(1, "CLOTHES"), added], [1, 0, 1, 1, 1, 0.3, 39])
        np.testing.assert_allclose(table.loc[(1, "FOOTWEAR"), added], [1, 0, 2, 0, 0, np.nan, np.nan])
        train, labels, valid, test = self._split()
        with patch.object(transformer, "_predict_partition", wraps=transformer._predict_partition) as fit:
            features = transformer.build_fold(train, labels, valid, test)
        expected_splits = StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(train, labels)
        self.assertEqual(fit.call_count, 5)
        for call, (tr, va) in zip(fit.call_args_list, expected_splits):
            _, fit_rows, allowed_ids, y_fit, score_rows, _ = call.args
            fit_ids = fit_rows.index.get_level_values("customer_id")
            self.assertEqual(set(fit_ids), set(train.iloc[tr]))
            self.assertEqual(set(allowed_ids), set(train.iloc[tr]))
            self.assertEqual(set(score_rows.index.get_level_values("customer_id")), set(train.iloc[va]) | set(valid) | set(test))
            np.testing.assert_array_equal(y_fit, labels[tr])

        for frame, ids in zip(features, (train, valid, test)):
            self.assertEqual(frame.shape, (len(ids), 25))
            self.assertTrue(frame.dtypes.eq(np.dtype("float32")).all())
            pd.testing.assert_index_equal(frame.index, pd.Index(ids))
        sparse = features[0].loc[0]
        required = sparse.drop(["pair_rep_p_min", "pair_rep_p_mean", "pair_p_fw", "pair_p_ac", "pair_p_pb", "pair_p_hm"])
        self.assertTrue(np.isfinite(required).all())
        self.assertEqual(sparse["pair_p_min"], sparse["pair_p_min2"])
        self.assertEqual(sparse["pair_p_std"], 0.0)
        self.assertTrue(np.isnan(sparse["pair_rep_p_min"]))

        late = self.orders.iloc[:3].copy()
        late["order_date"] += pd.Timedelta(days=1)
        late["order_id"] += 1000
        late["paid_price"] = 2000
        changed = self._transformer(orders=pd.concat([self.orders, late], ignore_index=True))
        pd.testing.assert_frame_equal(table, changed.pair_table)
        for before, after in zip(features, changed.build_fold(train, labels, valid, test)):
            pd.testing.assert_frame_equal(before, after)

    def test_outer_validation_labels_and_fold_cache_are_isolated(self) -> None:
        train, labels, valid, test = self._split()
        altered = self.targets.copy()
        altered.loc[24:, "target"] = 1 - altered.loc[24:, "target"]
        with tempfile.TemporaryDirectory() as tmp:
            transformer = self._transformer(cache_dir=Path(tmp))
            original = transformer.build_fold(train, labels, valid, test)
            changed = self._transformer(targets=altered)
            for before, after in zip(original, changed.build_fold(train, labels, valid, test)):
                pd.testing.assert_frame_equal(before, after)
            cached = self._transformer(targets=altered, cache_dir=Path(tmp))
            with patch.object(cached, "_predict_inner", side_effect=AssertionError("Should use disk cache")):
                for before, after in zip(original, cached.build_fold(train, labels, valid, test)):
                    pd.testing.assert_frame_equal(before, after)
            cached.build_fold(train, 1 - labels, valid, test)
            cached.build_fold(train, labels, valid.iloc[::-1], test)
            self.assertEqual(len(list(Path(tmp).glob("*.parquet"))), 3)

    def test_pair_primary_ranks_tie_and_ignore_secondary_categories(self) -> None:
        self.products.loc[2] = [2, "HOME", "C", "OTHER"]
        row = self.orders.iloc[:1]
        orders = pd.concat([
            row, row.assign(order_id=1, product_id=1, order_date=row.order_date - pd.Timedelta(days=20)),
            row.assign(order_id=2, product_id=0, order_date=row.order_date - pd.Timedelta(days=40)),
            row.assign(order_id=3, product_id=0, order_date=row.order_date - pd.Timedelta(days=60)),
            row.assign(product_id=1), row.assign(product_id=1), row.assign(product_id=2),
        ], ignore_index=True)
        table = self._transformer(orders=orders).pair_table.loc[0]
        selected = ["c_cnt_first2", "c_cnt_before_last3", "c_prim_rank", "c_is_dom_prim", "c_is_max_run_cat"]
        np.testing.assert_array_equal(table.loc[["CLOTHES", "FOOTWEAR", "HOME"], selected], [
            [2, 1, 1, 1, 0], [0, 0, 1, 1, 1], [0, 0, 99, 0, 0],
        ])

    def test_loco_excludes_recipient_and_preserves_singletons(self) -> None:
        pairs = pd.DataFrame(
            {
                "cnt": [1, 4, 2, 1], "rec": [30, 25, 14, 14], "ni_sum": [1, 6, 7, 1],
                "is_last_primary": [0, 0, 1, 1], "c_is_dom_prim": [1, 1, 0, 1],
            },
            index=pd.MultiIndex.from_tuples(
                [(1, "ACCESSORIES"), (1, "CLOTHES"), (1, "FOOTWEAR"), (2, "CLOTHES")],
                names=["customer_id", "category"],
            ),
        )
        scores = np.array([0.1, 0.4, 0.8, 0.3])
        messages = _loco_messages(pairs, scores)
        for i in range(3):
            others = np.delete(scores[:3], i)
            np.testing.assert_allclose(
                messages.iloc[i, :5],
                [others.min(), others.max(), others.mean(), logit(others).mean(), logit(others).sum()],
            )
            changed = scores.copy()
            changed[i] = 0.4  # Includes a tied minimum or maximum in another recipient's message.
            np.testing.assert_allclose(_loco_messages(pairs, changed).iloc[i], messages.iloc[i], atol=1e-7)
        self.assertTrue(messages.iloc[3, :4].isna().all())
        self.assertEqual(messages.iloc[3]["msg_other_z_sum"], 0)
        np.testing.assert_allclose(messages["msg_last_cat_p"], [0.8, 0.8, np.nan, np.nan])
        np.testing.assert_allclose(messages["msg_dom_cat_p"], [np.nan, np.nan, 0.1, np.nan])
        aggregated = _aggregate_scores(pairs, scores, extended=True).loc[1]
        np.testing.assert_allclose(
            aggregated[["pair_p_wmean_cnt", "pair_p_wmean_it", "pair_diff_rec_min", "pair_diff_dom_min", "pair_p_cl"]],
            [(0.1 + 4 * 0.4 + 2 * 0.8) / 7, (0.1 + 6 * 0.4 + 7 * 0.8) / 14, 0.7, 0.3, 0.4],
        )

    def test_all_streams_exclude_outer_labels_and_post_cutoff_orders(self) -> None:
        train, labels, valid, test = self._split()
        transformer = self._transformer(full=True)
        self.assertFalse(transformer.customer_weighted)
        with self.assertRaisesRegex(ValueError, "disjoint"):
            transformer.build_fold(train, labels, train.iloc[:2])
        pass1_outputs = []
        original_crossfit = transformer._crossfit

        def capture_crossfit(*args, **kwargs):
            result = original_crossfit(*args, **kwargs)
            if not kwargs:
                pass1_outputs.append(result[1])
            return result

        with (
            patch.object(transformer, "_predict_inner", wraps=transformer._predict_inner) as models,
            patch.object(transformer, "_crossfit", side_effect=capture_crossfit) as crossfit,
            patch.object(transformer, "_predict_partition", wraps=transformer._predict_partition) as partitions,
            patch.object(transformer, "_message_pass", wraps=transformer._message_pass) as message_pass,
        ):
            original = transformer.build_fold(train, labels, valid, test)
        self.assertEqual(models.call_count, 50)
        self.assertEqual({call.args[0] for call in models.call_args_list}, {"lgb", "xgb", "cat"})
        for call in models.call_args_list:
            self.assertIsNone(call.kwargs["sample_weight"])
            _, fitting, _, stopping, _, scored, _, _ = call.args
            fit_ids = set(fitting.index.get_level_values("customer_id"))
            stop_ids = set(stopping.index.get_level_values("customer_id"))
            score_ids = set(scored.index.get_level_values("customer_id"))
            self.assertFalse(fit_ids & stop_ids)
            self.assertFalse((fit_ids | stop_ids) & score_ids)
            self.assertTrue((fit_ids | stop_ids).issubset(train))
        self.assertEqual(crossfit.call_count, 8)
        self.assertEqual(len(pass1_outputs), 3)
        np.testing.assert_allclose(message_pass.call_args.args[4], np.mean(pass1_outputs, axis=0))
        nested = crossfit.call_args_list[3:]
        for call, (tr, va) in zip(nested, StratifiedKFold(5, shuffle=True, random_state=1042).split(train, labels)):
            _, _, allowed, fitted_labels, held, _ = call.args
            self.assertEqual(call.kwargs["n_splits"], 4)
            self.assertEqual(set(allowed), set(train.iloc[tr]))
            np.testing.assert_array_equal(fitted_labels, labels[tr])
            self.assertEqual(set(held.index.get_level_values("customer_id")), set(train.iloc[va]))
        for seed in range(1042, 1047):
            shared = [call.args for call in partitions.call_args_list if call.args[-1] == seed]
            self.assertEqual([call[0] for call in shared], ["lgb", "cat", "xgb"])
            for call in shared[1:]:
                self.assertIs(call[1], shared[0][1])  # Same augmented fit matrix.
                self.assertIs(call[4], shared[0][4])  # Same augmented score matrix.

        altered = self.targets.copy()
        altered.loc[24:, "target"] = 1 - altered.loc[24:, "target"]
        late = self.orders.iloc[[0, 24, 30]].assign(product_id=1, paid_price=8000.0)
        late["order_date"] += pd.Timedelta(days=1)
        late["order_id"] += 1000
        changed = self._transformer(
            targets=altered, orders=pd.concat([self.orders, late], ignore_index=True), full=True,
        )
        pd.testing.assert_frame_equal(transformer.pair_table, changed.pair_table)
        for before, after in zip(original, changed.build_fold(train, labels, valid, test)):
            self.assertEqual(before.shape[1], 114)
            self.assertTrue(before.dtypes.eq(np.dtype("float32")).all())
            prefixes = ("pair_", "px_pair_", "pc_pair_", "mp_pair_", "mpc_pair_", "mpx_pair_")
            self.assertEqual([sum(c.startswith(prefix) for c in before) for prefix in prefixes], [25, 16, 16, 25, 16, 16])
            pd.testing.assert_frame_equal(before, after)

    def test_basket_table_retains_first_two_and_last_twelve_positions(self) -> None:
        older = self.orders.iloc[np.repeat(0, 17)].copy()
        older["order_id"] = np.arange(1000, 1017)
        older["product_id"] = np.arange(17) % 2
        older["order_date"] -= pd.to_timedelta(np.arange(3, 20), unit="D")
        transformer = self._basket_transformer(orders=pd.concat([self.orders, older], ignore_index=True))
        table = transformer.basket_table
        expected_inputs = (
            "ord_idx rev_idx pos_frac is_first is_last dbs gap next_gap gap_to_gmed next_gap_to_gmed "
            "gap_eq_gmed same_prev same_next same_prev2 same_as_last same_as_first run_len n_cats n_items "
            "spend spend_to_aov disc loy cat_code pcnt c_prim_rec c_prim_gmed c_prim_pmed c_prim_in_z15 "
            "c_prim_in_core c_prim_in_deadlag ov_nord ov_rec ov_gmed ov_pmed ov_active ov_ncat "
            "ov_streak ov_sw_rate ov_c0_eq_c1 ov_c1_eq_c2 ov_c2_eq_c3 ov_eb3 ov_fb0 ov_ncat_last3 "
            "ov_ncat_first2 ov_ncat_before_last3 ov_n_cats_ge2 ov_last_cat_cnt ov_max_run_at_head "
            "ov_p_div_g ov_abs_p45 ov_n5_2_2_act ov_last3_eq3_act ov_b3_is1_last3_2_act ov_wave_on_exact"
        ).split()
        self.assertEqual(list(table.columns), expected_inputs)
        self.assertEqual(table.shape[1], 56)
        self.assertTrue(table.dtypes.eq(np.dtype("float32")).all())
        kept = table.loc[0]
        np.testing.assert_array_equal(kept.index, [0, 1, *range(6, 18)])
        np.testing.assert_array_equal(kept["ov_nord"], np.repeat(18, 14))
        self.assertEqual(kept.loc[0, "is_first"], 1)
        self.assertEqual(kept.loc[17, "is_last"], 1)
        self.assertEqual(kept.loc[17, "gap"], 3)
        self.assertEqual(kept.loc[17, "ov_ncat"], 2)
        self.assertEqual(kept.loc[17, "gap_to_gmed"], 3)

        scored = table.loc[table.index.get_level_values("customer_id") == 0]
        p = (scored["ord_idx"].to_numpy(dtype=np.float64) + 1) / 20
        aggregated = _aggregate_basket_scores(scored, p).loc[0]
        self.assertEqual(len(aggregated), 17)
        np.testing.assert_allclose(
            aggregated[["ord_p_first", "ord_p_rev0", "ord_p_rev4", "ord_p_range"]],
            [1 / 20, 18 / 20, 14 / 20, 17 / 20],
        )
        self.assertAlmostEqual(aggregated["ord_p_fh_mean"], np.mean([1, 2, 7, 8, 9]) / 20)
        self.assertAlmostEqual(aggregated["ord_p_sh_mean"], np.mean(np.arange(10, 19)) / 20)

    def test_basket_fold_isolates_cutoff_outer_labels_and_early_stopping(self) -> None:
        train, labels, valid, test = self._split()
        altered = self.targets.copy()
        altered.loc[24:, "target"] = 1 - altered.loc[24:, "target"]
        late = self.orders.iloc[[0, 24, 30]].assign(product_id=1, paid_price=8000.0)
        late["order_date"] += pd.Timedelta(days=1)
        late["order_id"] += 1000
        changed = self._basket_transformer(altered, pd.concat([self.orders, late], ignore_index=True), full=True)
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            transformer = self._basket_transformer(cache_dir=cache_dir, full=True)
            self.assertTrue(transformer.customer_weighted)
            self.assertEqual(transformer._cache_config[1], "v3")
            with (
                patch.object(transformer, "_predict_inner", wraps=transformer._predict_inner) as fit,
                patch.object(transformer, "_crossfit", wraps=transformer._crossfit) as crossfit,
                patch.object(transformer, "_predict_partition", wraps=transformer._predict_partition) as partitions,
            ):
                original = transformer.build_fold(train, labels, valid, test)
            self.assertEqual(fit.call_count, 40)
            self.assertEqual(crossfit.call_count, 6)
            for call, (tr, va) in zip(
                crossfit.call_args_list[1:], StratifiedKFold(5, shuffle=True, random_state=1042).split(train, labels),
            ):
                family, _, allowed, fitted_labels, held_rows, _ = call.args
                self.assertEqual((family, call.kwargs["n_splits"]), ("lgb", 4))
                self.assertEqual(set(allowed), set(train.iloc[tr]))
                np.testing.assert_array_equal(fitted_labels, labels[tr])
                self.assertEqual(set(held_rows.index.get_level_values("customer_id")), set(train.iloc[va]))
            for seed in range(1042, 1047):
                shared = [call.args for call in partitions.call_args_list if call.args[-1] == seed]
                self.assertEqual([call[0] for call in shared], ["lgb", "cat", "xgb"])
                for call in shared[1:]:
                    self.assertIs(call[1], shared[0][1])
                    self.assertIs(call[4], shared[0][4])
            unequal_row_counts = False
            for call in fit.call_args_list:
                _, fitting, _, stopping, _, scored, _, _ = call.args
                fit_ids = set(fitting.index.get_level_values("customer_id"))
                stop_ids = set(stopping.index.get_level_values("customer_id"))
                score_ids = set(scored.index.get_level_values("customer_id"))
                self.assertTrue(stop_ids)
                self.assertFalse(fit_ids & stop_ids)
                self.assertFalse((fit_ids | stop_ids) & score_ids)
                self.assertTrue((fit_ids | stop_ids).issubset(train))
                weights = pd.Series(call.kwargs["sample_weight"], index=fitting.index)
                totals = weights.groupby(level="customer_id").sum()
                self.assertAlmostEqual(weights.mean(), 1.0)
                np.testing.assert_allclose(totals, len(weights) / len(fit_ids))
                unequal_row_counts |= weights.nunique() > 1
            self.assertTrue(unequal_row_counts)
            pd.testing.assert_frame_equal(transformer.basket_table, changed.basket_table)
            recomputed = changed.build_fold(train, labels, valid, test)
            for index, before, after in zip((train, valid, test), original, recomputed):
                self.assertEqual(before.shape, (len(index), 54))
                pd.testing.assert_index_equal(before.index, pd.Index(index))
                self.assertTrue(before.dtypes.eq(np.dtype("float32")).all())
                prefixes = ("ord_", "mp_ord_", "mpc_ord_", "mpx_ord_")
                self.assertEqual([sum(c.startswith(prefix) for c in before) for prefix in prefixes], [17, 17, 10, 10])
                pd.testing.assert_frame_equal(before, after)
            cached = self._basket_transformer(cache_dir=cache_dir, full=True)
            with patch.object(cached, "_predict_inner", side_effect=AssertionError("Should use disk cache")):
                for before, restored in zip(original, cached.build_fold(train, labels, valid, test)):
                    pd.testing.assert_frame_equal(before, restored)
            self.assertEqual(len(list(cache_dir.glob("*.parquet"))), 1)

    def test_basket_lobo_is_bidirectional_and_masks_self_and_gaps(self) -> None:
        rows = pd.DataFrame(
            {"is_first": [0, 1, 1, 0, 0], "is_last": [0, 1, 0, 0, 1]},
            index=pd.MultiIndex.from_tuples(
                [(1, 2), (2, 0), (1, 0), (1, 1), (1, 7)], names=["customer_id", "ord_idx"],
            ),
        )
        scores = np.array([0.6, 0.9, 0.2, 0.4, 0.8])
        messages = _basket_lobo_messages(rows, scores)
        self.assertEqual(messages.shape, (5, 8))
        self.assertTrue(messages.dtypes.eq(np.dtype("float32")).all())
        np.testing.assert_allclose(messages.iloc[:, 4:], [
            [0.4, np.nan, 0.2, 0.8],
            [np.nan, np.nan, np.nan, np.nan],
            [np.nan, 0.4, np.nan, 0.8],
            [0.2, 0.6, 0.2, 0.8],
            [np.nan, np.nan, 0.2, np.nan],
        ])
        self.assertTrue(messages.loc[(2, 0)].isna().all())
        first_customer = rows.index.get_level_values("customer_id") == 1
        for i in (0, 2, 3, 4):
            others = scores[first_customer & (np.arange(len(scores)) != i)]
            np.testing.assert_allclose(messages.iloc[i, :4], [others.min(), others.max(), others.mean(), logit(others).mean()], atol=1e-7)
            changed = scores.copy()
            changed[i] = 0.3
            np.testing.assert_allclose(_basket_lobo_messages(rows, changed).iloc[i], messages.iloc[i], atol=1e-7)

    def test_fold_smoke_cv_chains_pair_and_basket_and_checks_march(self) -> None:
        train, test = self.targets.iloc[:30], self.targets.iloc[30:].reset_index(drop=True)
        sample = test[["customer_id"]].assign(score=0.5)
        transformer = self._transformer()
        basket = self._basket_transformer()

        class StubCatalog:
            def build_fold(self, train_ids, y_train, *score_ids):
                return tuple(
                    pd.DataFrame({"catalog_feature": np.ones(len(ids))}, index=pd.Index(ids))
                    for ids in (train_ids, *score_ids)
                )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = PipelinePaths(
                data_dir=root, cache_dir=root / "cache", experiments_dir=root / "experiments",
                oof_dir=root / "oof", preds_dir=root / "preds", submissions_dir=root / "submissions",
            )
            with (
                patch.object(transformer, "build_fold", wraps=transformer.build_fold) as build,
                patch.object(basket, "build_fold", wraps=basket.build_fold) as build_basket,
            ):
                result = run_experiment(
                    "pair_smoke", train, test, sample,
                    pd.DataFrame({"base": np.arange(len(train))}), pd.DataFrame({"base": np.arange(len(test))}),
                    model_name="lightgbm", model_params={"n_estimators": 4, "min_child_samples": 2, "n_jobs": 1},
                    n_splits=3, seeds=[42, 1024], paths=paths, infold_catalog=StubCatalog(),
                    infold_pair=transformer, infold_basket=basket,
                )
            for built in (build, build_basket):
                self.assertEqual(built.call_count, 4)
                pd.testing.assert_series_equal(built.call_args.args[0], train.customer_id.iloc[:20])
                np.testing.assert_array_equal(built.call_args.args[1], train.target.iloc[:20])
                pd.testing.assert_series_equal(built.call_args.args[2], train.customer_id.iloc[20:])
            log = pd.read_csv(paths.experiments_dir / "log.csv").iloc[0]
            self.assertEqual(log["feature_blocks"], "infold_catalog,infold_pair,infold_basket")
            self.assertEqual(log["n_features"], 44)
            self.assertTrue(np.isfinite(result.oof_preds).all())
            self.assertTrue(np.isfinite(result.test_preds).all())
            self.assertTrue(np.isfinite(result.temporal_mar_ap20))


class TestCohortRankers(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(11)
        dates = pd.Series(["2022-01-01"] * 700 + ["2022-02-01"] * 1100)
        self.dates = dates.iloc[rng.permutation(len(dates))].reset_index(drop=True)
        self.features = pd.DataFrame(rng.standard_normal((len(dates), 3)), columns=["rfm_a", "rfm_b", "rfm_c"])
        self.target = (self.features["rfm_a"] + 0.5 * rng.standard_normal(len(dates)) > 0).to_numpy(dtype=np.int64)
        self.validation = rng.permutation(len(dates))[:200]
        self.training = np.setdiff1d(np.arange(len(dates)), self.validation)

    def _fit_and_check(self, name, params, *, cat_cols=None):
        model = create_model(name, params)
        fit_dates = _ranking_fit_kwargs(name, self.dates, self.training, self.validation)
        model.fit(
            self.features.iloc[self.training], self.target[self.training],
            self.features.iloc[self.validation], self.target[self.validation],
            cat_cols=cat_cols, **fit_dates,
        )
        scores = model.predict_proba(self.features.iloc[self.validation])
        self.assertEqual(scores.shape, (len(self.validation),))
        self.assertEqual(scores.dtype, np.float64)
        self.assertTrue(np.isfinite(scores).all() and ((0.0 < scores) & (scores < 1.0)).all())
        self.assertGreater(scores.std(), 0.0)
        self.assertEqual(len(model.get_feature_importance(list(self.features.columns))), self.features.shape[1])
        return model

    def _assert_cohort_pure(self, indexes, groups, expected_rows):
        np.testing.assert_array_equal(np.sort(indexes), np.sort(expected_rows))
        self.assertEqual(sum(groups), len(indexes))
        for query in np.split(indexes, np.cumsum(groups)[:-1]):
            self.assertEqual(self.dates.loc[query].nunique(), 1)

    def test_lightgbm_ranker_uses_cohort_pure_queries_and_finite_scores(self) -> None:
        dates = self.dates
        order, groups = _cohort_query_order(dates, seed=42)
        self.assertEqual(groups, [700, 500, 600])
        self._assert_cohort_pure(order, groups, np.arange(len(dates)))
        np.testing.assert_array_equal(order, _cohort_query_order(dates, seed=42)[0])
        self.assertFalse(np.array_equal(order, _cohort_query_order(dates, seed=1024)[0]))

        model = self._fit_and_check("lgb_rank", {
            "n_jobs": 2, "n_estimators": 16, "early_stopping_rounds": 4,
            "colsample_bytree": 1.0, "min_child_samples": 10, "reg_alpha": 0.0,
        })
        self.assertIn("ndcg@100", model.model.evals_result_["valid_0"])

    def test_lightgbm_ranker_accepts_custom_query_size_and_eval_at(self) -> None:
        from lightgbm import LGBMRanker

        with patch.object(LGBMRanker, "fit", autospec=True, side_effect=LGBMRanker.fit) as fit:
            model = self._fit_and_check("lgb_rank", {
                "objective": "rank_xendcg", "n_jobs": 2, "n_estimators": 16, "early_stopping_rounds": 4,
                "colsample_bytree": 1.0, "min_child_samples": 10, "reg_alpha": 0.0,
                "query_size": 1000, "eval_at": [200],
            })
        kwargs = fit.call_args.kwargs
        self.assertEqual(len(kwargs["group"]), 2)
        self._assert_cohort_pure(fit.call_args.args[1].index.to_numpy(), kwargs["group"], self.training)
        self.assertEqual(list(model.model.evals_result_["valid_0"]), ["ndcg@200"])

    def test_xgboost_ranker_receives_cohort_pure_groups(self) -> None:
        from xgboost import XGBRanker

        with patch.object(XGBRanker, "fit", autospec=True, side_effect=XGBRanker.fit) as fit:
            model = self._fit_and_check("xgb_rank", {
                "n_jobs": 2, "n_estimators": 16, "early_stopping_rounds": 4,
                "colsample_bytree": 1.0, "min_child_weight": 1, "reg_alpha": 0.0,
            })
        kwargs = fit.call_args.kwargs
        self._assert_cohort_pure(fit.call_args.args[1].index.to_numpy(), kwargs["group"], self.training)
        self._assert_cohort_pure(kwargs["eval_set"][0][0].index.to_numpy(), kwargs["eval_group"][0], self.validation)
        self.assertIn("ndcg@100", model.model.evals_result()["validation_0"])

    def test_catboost_ranker_receives_cohort_pure_pool_group_ids(self) -> None:
        from catboost import Pool

        self.features["category"] = pd.Categorical(np.where(self.features["rfm_b"] > 0, "a", "b"))
        with patch("catboost.Pool", wraps=Pool) as pool:
            self._fit_and_check("cat_rank", {
                "thread_count": 2, "iterations": 16, "early_stopping_rounds": 4,
            }, cat_cols=["category"])
        self.assertEqual(pool.call_count, 2)
        for call, rows in zip(pool.call_args_list, (self.training, self.validation)):
            group_ids = call.kwargs["group_id"]
            starts = np.flatnonzero(np.diff(group_ids)) + 1
            groups = np.diff(np.r_[0, starts, len(group_ids)])
            np.testing.assert_array_equal(group_ids, np.repeat(np.arange(len(groups)), groups))
            self._assert_cohort_pure(call.args[0].index.to_numpy(), groups, rows)

    def test_xgboost_ranker_honors_pairwise_and_map_overrides(self) -> None:
        model = self._fit_and_check("xgb_rank", {
            "objective": "rank:pairwise", "eval_metric": "map@100",
            "n_jobs": 2, "n_estimators": 16, "early_stopping_rounds": 4,
            "colsample_bytree": 1.0, "min_child_weight": 1, "reg_alpha": 0.0,
        })
        self.assertEqual(model.model.get_xgb_params()["objective"], "rank:pairwise")
        self.assertIn("map@100", model.model.evals_result()["validation_0"])


class TestFoldFeatureSelection(unittest.TestCase):
    def test_selection_excludes_validation_labels_and_reuses_columns_across_seeds(self) -> None:
        rng = np.random.default_rng(92)
        dates = np.repeat(["2022-01-01", "2022-02-01", "2022-03-01"], 80)
        y = np.tile([0, 1], 120)
        train = pd.DataFrame({"customer_id": np.arange(240), "scoring_date": dates, "target": y})
        X = pd.DataFrame({
            "signal": y + rng.normal(0, 0.2, len(y)),
            "noise": rng.normal(size=len(y)),
            "brand": pd.Categorical(["a"] * len(y)),
        })
        test = pd.DataFrame({"customer_id": np.arange(240, 245), "scoring_date": "2022-04-01"})
        X_test = X.iloc[:5].reset_index(drop=True)
        folds = [(np.flatnonzero(dates != date), np.flatnonzero(dates == date)) for date in np.unique(dates)]

        def run(frame, root):
            selected = []

            def select(features, labels, cat_cols, top_k, seed):
                columns = _select_fold_features(features, labels, cat_cols, top_k, seed)
                selected.append(columns)
                return columns

            paths = PipelinePaths(
                data_dir=root, cache_dir=root / "cache", experiments_dir=root / "experiments",
                oof_dir=root / "oof", preds_dir=root / "preds", submissions_dir=root / "submissions",
            )
            with (
                patch("src.experiment.make_stratified_cohort_folds", return_value=folds),
                patch("src.experiment._select_fold_features", side_effect=select),
                patch("src.experiment.create_model") as factory,
                patch.object(LightGBMModel, "fit", autospec=True, side_effect=LightGBMModel.fit) as fit,
            ):
                model = factory.return_value
                model.predict_proba.side_effect = lambda features: np.full(len(features), 0.5)
                model.get_feature_importance.return_value = None
                run_experiment(
                    "selector", frame, test, test[["customer_id"]].assign(score=0.5), X, X_test,
                    select_top_k=2, n_splits=3, seeds=[42, 1024], paths=paths,
                )
            self.assertEqual(len(selected), 4)
            self.assertEqual(fit.call_count, 4)
            outer_train = [tr for tr, _ in folds] + [folds[2][0]]
            for call, idx in zip(fit.call_args_list, outer_train):
                _, fit_features, fit_y = call.args
                stop_features = call.kwargs["X_val"]
                self.assertEqual(len(stop_features), len(idx) // 8)
                self.assertFalse(set(fit_features.index) & set(stop_features.index))
                self.assertEqual(set(fit_features.index) | set(stop_features.index), set(idx))
                np.testing.assert_array_equal(fit_y, frame.target.loc[fit_features.index])
                np.testing.assert_array_equal(call.kwargs["y_val"], frame.target.loc[stop_features.index])
            actual_columns = [call.args[0].columns.tolist() for call in model.fit.call_args_list]
            self.assertEqual(actual_columns, selected[:3] * 2 + selected[3:] * 2)
            called_columns = [call.args[0].columns.tolist() for call in model.predict_proba.call_args_list]
            self.assertEqual(called_columns, [columns for columns in selected[:3] * 2 for _ in range(2)] + selected[3:] * 2)
            self.assertTrue(all(len(columns) == 2 and "brand" in columns for columns in selected))
            log = pd.read_csv(paths.experiments_dir / "log.csv").iloc[0]
            self.assertEqual(log.n_features, 2)
            self.assertIn("select_top_k=2", log.notes)
            return selected

        changed = train.copy()
        changed.loc[dates == "2022-03-01", "target"] = 1 - changed.loc[dates == "2022-03-01", "target"]
        with tempfile.TemporaryDirectory() as tmp:
            original = run(train, Path(tmp) / "original")
            mutated = run(changed, Path(tmp) / "mutated")
        self.assertEqual(original[2:], [["signal", "brand"], ["signal", "brand"]])
        self.assertEqual(original[2:], mutated[2:])

    def test_drop_zero_gain_keeps_categories_and_is_fold_local(self) -> None:
        dates = np.repeat(["2022-01-01", "2022-02-01", "2022-03-01"], 80)
        y = np.tile([0, 1], 120)
        train = pd.DataFrame({"customer_id": np.arange(240), "scoring_date": dates, "target": y})
        X = pd.DataFrame({
            "signal": y,
            "history": y * (dates != "2022-02-01"),
            "constant": 1.0,
            "dead_noise": np.where(np.arange(240) == 3, 0.437, 0.0),
            "brand": pd.Categorical(["a"] * len(y)),
        })
        test = pd.DataFrame({"customer_id": np.arange(240, 245), "scoring_date": "2022-04-01"})
        sample_sub = test[["customer_id"]].assign(score=0.5)
        folds = [(np.flatnonzero(dates != date), np.flatnonzero(dates == date)) for date in np.unique(dates)]

        def run(frame, root):
            paths = PipelinePaths(
                data_dir=root, cache_dir=root / "cache", experiments_dir=root / "experiments",
                oof_dir=root / "oof", preds_dir=root / "preds", submissions_dir=root / "submissions",
            )
            with (
                patch("src.experiment.make_stratified_cohort_folds", return_value=folds),
                patch("src.experiment._select_fold_features", wraps=_select_fold_features) as select,
                patch("src.experiment.create_model") as factory,
            ):
                model = factory.return_value
                model.predict_proba.side_effect = lambda features: np.full(len(features), 0.5)
                model.get_feature_importance.return_value = None
                run_experiment(
                    "pruned", frame, test, sample_sub, X, X.iloc[:5],
                    drop_zero_gain=True, n_splits=3, seeds=[42, 1024], paths=paths,
                )
            self.assertEqual(select.call_count, 4)
            for call, tr in zip(select.call_args_list, [tr for tr, _ in folds] + [folds[2][0]]):
                selector_X, selector_y, categories, top_k, seed = call.args
                pd.testing.assert_frame_equal(selector_X, X.iloc[tr])
                np.testing.assert_array_equal(selector_y, frame.target.iloc[tr])
                self.assertEqual((categories, top_k, seed), (["brand"], None, 42))
            fit_columns = [call.args[0].columns.tolist() for call in model.fit.call_args_list]
            self.assertEqual(fit_columns[:3], fit_columns[3:6])
            self.assertEqual(fit_columns[6], fit_columns[7])
            self.assertTrue(all(call.kwargs["cat_cols"] == ["brand"] for call in model.fit.call_args_list))
            self.assertTrue(all("brand" in cols and "constant" not in cols and "dead_noise" not in cols
                                for cols in fit_columns))
            log = pd.read_csv(paths.experiments_dir / "log.csv").iloc[0]
            self.assertAlmostEqual(log.n_features, sum(map(len, fit_columns[:3])) / 3)
            self.assertIn("drop_zero_gain=True", log.notes)
            return fit_columns

        changed = train.copy()
        changed.loc[dates == "2022-03-01", "target"] = 1 - changed.loc[dates == "2022-03-01", "target"]
        with tempfile.TemporaryDirectory() as tmp:
            original = run(train, Path(tmp) / "original")
            mutated = run(changed, Path(tmp) / "mutated")
        self.assertEqual(original[:3], [["signal", "brand"], ["signal", "history", "brand"], ["signal", "brand"]])
        self.assertEqual(original[5:], mutated[5:])


class TestSampleWeightPower(unittest.TestCase):
    def test_classifier_wrappers_send_weights_only_to_training(self) -> None:
        from catboost import CatBoostClassifier
        from lightgbm import LGBMClassifier
        from xgboost import XGBClassifier

        X = pd.DataFrame({"signal": np.arange(48) % 2, "brand": ["a", "b", "c"] * 16})
        y = X["signal"].to_numpy()
        weight = np.linspace(0.5, 1.5, 36)
        settings = (
            ("lightgbm", LGBMClassifier, {"n_estimators": 4, "min_child_samples": 2, "n_jobs": 1}),
            ("catboost", CatBoostClassifier, {"iterations": 4, "thread_count": 1, "allow_writing_files": False}),
            ("xgboost", XGBClassifier, {"n_estimators": 4, "min_child_weight": 1, "n_jobs": 1}),
        )
        for name, backend, params in settings:
            with self.subTest(model=name):
                model = create_model(name, params)
                with patch.object(backend, "fit", autospec=True, side_effect=backend.fit) as fit:
                    model.fit(X.iloc[:36], y[:36], X.iloc[36:], y[36:], ["brand"], sample_weight=weight)
                _, fitting, *_ = fit.call_args.args
                kwargs = fit.call_args.kwargs
                if name == "catboost":
                    np.testing.assert_allclose(fitting.get_weight(), weight, rtol=1e-6)
                    np.testing.assert_array_equal(kwargs["eval_set"].get_weight(), np.ones(12))
                else:
                    np.testing.assert_array_equal(kwargs["sample_weight"], weight)
                    self.assertNotIn("eval_sample_weight", kwargs)
                    self.assertNotIn("sample_weight_eval_set", kwargs)
                self.assertTrue(np.isfinite(model.predict_proba(X.iloc[36:])).all())

    def test_cv_and_temporal_weights_are_independent_of_validation_labels(self) -> None:
        dates = np.repeat(["2022-01-01", "2022-02-01", "2022-03-01"], 8)
        train = pd.DataFrame({
            "customer_id": np.arange(len(dates)), "scoring_date": dates, "target": np.arange(len(dates)) % 2,
        })
        test = pd.DataFrame({"customer_id": [24, 25], "scoring_date": "2022-04-01"})
        sample_sub = test[["customer_id"]].assign(score=0.5)
        X = pd.DataFrame({"base": np.arange(len(dates))})
        X_test = pd.DataFrame({"base": test.customer_id})
        pair_score = pd.Series(np.tile([np.nan, -0.5, 0.1, 0.8, 1.2], 6))
        folds = [(np.flatnonzero(dates != date), np.flatnonzero(dates == date)) for date in np.unique(dates)]

        def fold_features(train_ids, labels, *score_ids):
            return (pair_score.loc[train_ids].to_frame("mp_pair_p_mean"), *(
                # Extreme validation/test scores should not affect the mean-one scaling.
                pd.DataFrame({"mp_pair_p_mean": 1.0}, index=ids) for ids in score_ids
            ))

        def run(frame, root):
            paths = PipelinePaths(
                data_dir=root, cache_dir=root / "cache", experiments_dir=root / "experiments",
                oof_dir=root / "oof", preds_dir=root / "preds", submissions_dir=root / "submissions",
            )
            with (
                patch("src.experiment.make_stratified_cohort_folds", return_value=folds),
                patch("src.experiment.create_model") as factory,
                patch("src.experiment._select_fold_features", return_value=["base"]),
            ):
                model = factory.return_value
                model.predict_proba.side_effect = lambda features: np.full(len(features), 0.5)
                model.get_feature_importance.return_value = None
                with patch("src.experiment.InFoldCategoryPairTransformer") as pair:
                    pair.return_value.build_fold.side_effect = fold_features
                    run_experiment(
                        "power", frame, test, sample_sub, X, X_test, n_splits=3, paths=paths, seeds=[42, 1024],
                        sample_weight_power=1.25, select_top_k=1, infold_pair=pair.return_value,
                    )

                with self.assertRaisesRegex(ValueError, "mp_pair_p_mean"):
                    run_experiment("missing", frame, test, sample_sub, X, X_test, paths=paths, sample_weight_power=1)
                with self.assertRaisesRegex(ValueError, "finite and positive"):
                    run_experiment("invalid", frame, test, sample_sub, X, X_test, paths=paths, sample_weight_power=0)

            calls = model.fit.call_args_list
            self.assertEqual(len(calls), 8)
            for call, tr in zip(calls, [idx for idx, _ in folds] * 2 + [folds[2][0]] * 2):
                expected = (0.20 + pair_score.loc[tr].fillna(0.34).clip(0.01, 0.99).to_numpy()) ** 1.25
                self.assertEqual(list(call.args[0]), ["base"])
                np.testing.assert_array_equal(call.args[0].index, tr)
                np.testing.assert_allclose(call.kwargs["sample_weight"], expected / expected.mean())
            self.assertIn("sample_weight_power=1.25", pd.read_csv(paths.experiments_dir / "log.csv").iloc[0].notes)
            return calls

        changed = train.copy()
        changed.loc[folds[2][1], "target"] = 1 - changed.loc[folds[2][1], "target"]
        with tempfile.TemporaryDirectory() as tmp:
            original = run(train, Path(tmp) / "original")
            mutated = run(changed, Path(tmp) / "mutated")
        for i in (2, 5, 6, 7):
            self.assertFalse(np.array_equal(original[i].kwargs["y_val"], mutated[i].kwargs["y_val"]))
            np.testing.assert_array_equal(original[i].kwargs["sample_weight"], mutated[i].kwargs["sample_weight"])


class TestMLPAndTopReranker(unittest.TestCase):
    mlp_params = {"hidden_layer_sizes": (8,), "batch_size": 16, "max_iter": 12,
                  "n_iter_no_change": 2, "tol": 0.1}
    top_params = {
        "stage1_params": {"n_estimators": 8, "min_child_samples": 4, "n_jobs": 2},
        "stage2_params": {"n_estimators": 8, "min_child_samples": 4, "n_jobs": 2},
    }

    def setUp(self) -> None:
        rng = np.random.default_rng(92)
        self.features = pd.DataFrame(rng.normal(size=(216, 3)), columns=["recency", "spend", "orders"])
        self.labels = (self.features["recency"] + rng.normal(size=len(self.features)) > 0).to_numpy(dtype=np.int64)

    def _assert_valid_scores(self, scores, n_rows):
        self.assertEqual(scores.shape, (n_rows,))
        self.assertEqual(scores.dtype, np.float64)
        self.assertTrue(np.isfinite(scores).all() and ((scores > 0) & (scores < 1)).all())

    def test_mlp_preprocessing_stays_inside_outer_training(self) -> None:
        features = self.features.assign(brand=pd.Categorical(["a", "b"] * 108))
        features.loc[0, "recency"] = np.inf
        features.loc[1, "spend"] = -np.inf
        features.loc[2, "orders"] = np.nan
        train, valid = features.iloc[:180], features.iloc[180:]
        altered = valid.assign(spend=1e9, orders=-1e9)
        first = create_model("mlp", self.mlp_params).fit(train, self.labels[:180], valid, self.labels[180:])
        second = create_model("mlp", self.mlp_params).fit(train, self.labels[:180], altered, 1 - self.labels[180:])
        expected = np.nanmedian(train.select_dtypes("number").replace([np.inf, -np.inf], np.nan), axis=0)
        np.testing.assert_allclose(first.model.named_steps["simpleimputer"].statistics_, expected)
        scores = first.predict_proba(valid)
        self._assert_valid_scores(scores, len(valid))
        np.testing.assert_array_equal(scores, second.predict_proba(valid.drop(columns="brand")))
        transformed = first.model[:-1].transform(altered.select_dtypes("number").to_numpy(dtype=np.float32))
        self.assertTrue(np.isfinite(transformed).all() and (np.abs(transformed) <= 5.0).all())

    def test_top45_cross_fits_stage1_and_passes_only_candidates_to_stage2(self) -> None:
        train, valid = self.features.iloc[:180], self.features.iloc[180:]
        target, val_target = self.labels[:180], self.labels[180:]
        model = create_model("lgb_top45", self.top_params)
        with patch.object(LightGBMModel, "fit", autospec=True, side_effect=LightGBMModel.fit) as fit:
            model.fit(train, target, valid, val_target)
        self.assertEqual(fit.call_count, 4)
        inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        p1_train = np.zeros(len(train))
        for call, (fit_idx, held_idx) in zip(fit.call_args_list[:3], inner.split(train, target)):
            base_model, fit_features, fit_y = call.args
            pd.testing.assert_frame_equal(fit_features, train.iloc[fit_idx])
            np.testing.assert_array_equal(fit_y, target[fit_idx])
            self.assertNotIn("X_val", call.kwargs)
            self.assertNotIn("y_val", call.kwargs)
            p1_train[held_idx] = base_model.predict_proba(train.iloc[held_idx])

        threshold = np.quantile(p1_train, 0.55)
        p1_val = np.mean([base.predict_proba(valid) for base in model._stage1], axis=0)
        stage2, selected_features, selected_labels = fit.call_args.args
        pd.testing.assert_frame_equal(selected_features, train.iloc[p1_train >= threshold])
        np.testing.assert_array_equal(selected_labels, target[p1_train >= threshold])
        pd.testing.assert_frame_equal(fit.call_args.kwargs["X_val"], valid.iloc[p1_val >= threshold])
        np.testing.assert_array_equal(fit.call_args.kwargs["y_val"], val_target[p1_val >= threshold])
        scores = model.predict_proba(valid)
        self._assert_valid_scores(scores, len(valid))
        np.testing.assert_allclose(scores, expit(0.5 * logit(p1_val) + 0.5 * logit(stage2.predict_proba(valid))))

    def test_top35_candidate_quantile_and_custom_stage2_weight(self) -> None:
        train, valid = self.features.iloc[:180], self.features.iloc[180:]
        model = create_model("lgb_top45", {"candidate_quantile": 0.65, "stage2_weight": 0.25})

        def stage1_scores(features):
            return (features.index.to_numpy() + 1) / (len(self.features) + 1)

        def predict(base_model, features):
            if base_model is model._stage2:
                return np.full(len(features), 0.7)
            return stage1_scores(features)

        with (
            patch.object(LightGBMModel, "fit", autospec=True) as fit,
            patch.object(LightGBMModel, "predict_proba", autospec=True, side_effect=predict),
        ):
            model.fit(train, self.labels[:180], valid, self.labels[180:])
            self.assertEqual(fit.call_count, 4)
            pd.testing.assert_frame_equal(fit.call_args.args[1], train.tail(63))
            np.testing.assert_array_equal(fit.call_args.args[2], self.labels[117:180])
            scores = model.predict_proba(valid)

        expected = expit(0.75 * logit(stage1_scores(valid)) + 0.25 * logit(0.7))
        np.testing.assert_allclose(scores, expected)

    def test_cat_top40_fits_native_categories_on_cross_fitted_candidates(self) -> None:
        features = self.features.assign(brand=pd.Categorical(
            [*np.tile(["a", "b", None], 60), *(["new"] * 36)],
        ))
        train, valid = features.iloc[:180], features.iloc[180:]
        target = self.labels[:180]
        model = create_model("cat_top40", {
            "stage1_params": self.top_params["stage1_params"],
            "stage2_params": {"iterations": 12, "thread_count": 2},
        })
        with (
            patch.object(LightGBMModel, "fit", autospec=True, side_effect=LightGBMModel.fit) as first,
            patch.object(CatBoostModel, "fit", autospec=True, side_effect=CatBoostModel.fit) as second,
        ):
            model.fit(train, target, valid, self.labels[180:], cat_cols=["brand"])
        self.assertEqual(first.call_count, 3)
        self.assertEqual(second.call_count, 1)
        p1_train = np.empty(len(train))
        inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        for call, (fit, held) in zip(first.call_args_list, inner.split(train, target)):
            base, fit_rows, fit_labels = call.args
            pd.testing.assert_frame_equal(fit_rows, train.iloc[fit])
            np.testing.assert_array_equal(fit_labels, target[fit])
            self.assertEqual(set(call.kwargs), {"cat_cols"})
            p1_train[held] = base.predict_proba(train.iloc[held])
        threshold = np.quantile(p1_train, 0.60)
        candidates = p1_train >= threshold
        stage2, fitted, fitted_labels = second.call_args.args
        pd.testing.assert_frame_equal(fitted, train.iloc[candidates])
        np.testing.assert_array_equal(fitted_labels, target[candidates])
        self.assertEqual(second.call_args.kwargs["cat_cols"], ["brand"])
        self.assertEqual(stage2.model.get_cat_feature_indices(), [3])
        p1 = model._predict_stage1(valid)
        scores = model.predict_proba(valid)
        self._assert_valid_scores(scores, len(valid))
        np.testing.assert_allclose(scores, expit(0.5 * logit(p1) + 0.5 * logit(stage2.predict_proba(valid))))

    def test_both_models_complete_synthetic_cv_and_temporal_holdout(self) -> None:
        train = pd.DataFrame({"customer_id": np.arange(180), "target": self.labels[:180],
                              "scoring_date": np.repeat(["2022-01-01", "2022-02-01", "2022-03-01"], 60)})
        test = pd.DataFrame({"customer_id": np.arange(180, 216), "scoring_date": "2022-04-01"})
        for model_name, params in (("mlp", self.mlp_params), ("lgb_top45", self.top_params)):
            with self.subTest(model=model_name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                paths = PipelinePaths(
                    data_dir=root, cache_dir=root / "cache", experiments_dir=root / "experiments",
                    oof_dir=root / "oof", preds_dir=root / "preds", submissions_dir=root / "submissions",
                )
                result = run_experiment(
                    model_name, train, test, test[["customer_id"]].assign(score=0.5),
                    self.features.iloc[:180], self.features.iloc[180:],
                    model_name=model_name, model_params=params, n_splits=3, paths=paths,
                )
                self._assert_valid_scores(result.oof_preds, len(train))
                self._assert_valid_scores(result.test_preds, len(test))
                self.assertTrue(np.isfinite(result.temporal_mar_ap20))


class TestEndToEndSmoke(unittest.TestCase):
    def test_synthetic_pipeline_end_to_end(self) -> None:
        rng = np.random.default_rng(42)
        train_dates = ["2022-01-01", "2022-02-01", "2022-03-01"]
        n_per_cohort = 60
        train_rows = []
        cid = 1
        for dt in train_dates:
            for _ in range(n_per_cohort):
                train_rows.append(
                    {"customer_id": cid, "scoring_date": dt, "target": int(rng.random() < 0.35)}
                )
                cid += 1
        train_df = pd.DataFrame(train_rows)
        train_df["scoring_date"] = pd.to_datetime(train_df["scoring_date"])

        test_df = pd.DataFrame(
            {
                "customer_id": np.arange(cid, cid + 40),
                "scoring_date": pd.to_datetime(["2022-04-01"] * 40),
            }
        )
        sample_sub = pd.DataFrame({"customer_id": test_df["customer_id"], "score": 0.5})

        products = pd.DataFrame(
            {
                "product_id": np.arange(1, 51),
                "brand": [f"brand_{i % 10}" for i in range(1, 51)],
                "category": [f"cat_{i % 5}" for i in range(1, 51)],
                "category2": [f"cat2_{i % 8}" for i in range(1, 51)],
                "gender_product": [["WOMEN", "MEN", "KIDS"][i % 3] for i in range(1, 51)],
            }
        )

        all_targets = pd.concat(
            [train_df[["customer_id", "scoring_date"]], test_df[["customer_id", "scoring_date"]]],
            ignore_index=True,
        )
        order_rows = []
        oid = 1
        for row in all_targets.itertuples(index=False):
            n_ord = int(rng.integers(1, 6))
            for _ in range(n_ord):
                days_ago = int(rng.integers(15, 500))
                odate = row.scoring_date - pd.Timedelta(days=days_ago)
                for _ in range(int(rng.integers(1, 3))):
                    order_rows.append(
                        {
                            "customer_id": row.customer_id,
                            "order_id": oid,
                            "order_date": odate,
                            "product_id": int(rng.integers(1, 51)),
                            "paid_price": float(rng.uniform(500, 15000)),
                            "loyalty_percent": float(rng.choice([0, 5, 10, 15, 20])),
                            "discount_percent": float(rng.choice([0, 10, 20, 30, 50])),
                        }
                    )
                oid += 1
        orders = pd.DataFrame(order_rows)

        blocks = ["rfm", "temporal", "catalog", "sessions_rhythm"]
        X_train, _ = build_feature_matrix(train_df, orders, products, block_names=blocks)
        X_test, _ = build_feature_matrix(test_df, orders, products, block_names=blocks)
        self.assertEqual(len(X_train), len(train_df))
        self.assertEqual(len(X_test), len(test_df))
        self.assertGreater(X_train.shape[1], 40)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            paths = PipelinePaths(
                data_dir=tmp_path,
                cache_dir=tmp_path / "cache",
                experiments_dir=tmp_path / "experiments",
                oof_dir=tmp_path / "oof",
                preds_dir=tmp_path / "preds",
                submissions_dir=tmp_path / "submissions",
            )
            res = run_experiment(
                run_id="smoke_histgbdt",
                train_df=train_df,
                test_df=test_df,
                sample_sub_df=sample_sub,
                X_train=X_train,
                X_test=X_test,
                model_name="histgbdt",
                model_params={"max_iter": 20, "min_samples_leaf": 5},
                feature_blocks=blocks,
                n_splits=3,
                make_submission=True,
                notes="synthetic smoke test",
                paths=paths,
            )
            self.assertTrue(0.0 <= res.cv_metrics["mean_monthly_ap20"] <= 1.0)
            self.assertIsNotNone(res.temporal_mar_ap20)
            self.assertTrue(np.isfinite(res.temporal_mar_ap20))
            self.assertTrue(np.isfinite(res.oof_preds).all())
            self.assertTrue(np.isfinite(res.test_preds).all())
            self.assertTrue((paths.oof_dir / "smoke_histgbdt.npy").exists())
            self.assertTrue((paths.preds_dir / "smoke_histgbdt.npy").exists())
            self.assertTrue((paths.experiments_dir / "log.csv").exists())
            self.assertIsNotNone(res.submission_path)
            self.assertTrue(res.submission_path.exists())


if __name__ == "__main__":
    unittest.main()
