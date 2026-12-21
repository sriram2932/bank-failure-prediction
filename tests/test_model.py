import unittest
from pathlib import Path

from bank_failure_prediction.data import generate_banks, load_csv
from bank_failure_prediction.model import (
    best_f1_threshold,
    calibration_bins,
    metrics_at_threshold,
    ranking_metrics,
    risk_band,
    split_banks,
    train,
)

ROOT = Path(__file__).resolve().parent.parent


class TestSplit(unittest.TestCase):
    def test_sixty_twenty_twenty(self):
        banks = generate_banks(1000, seed=42)
        train_banks, validation, test = split_banks(banks)
        self.assertEqual((len(train_banks), len(validation), len(test)), (600, 200, 200))

    def test_split_is_stratified(self):
        banks = generate_banks(1500, seed=42)
        overall = sum(b.failed for b in banks) / len(banks)
        for part in split_banks(banks):
            rate = sum(b.failed for b in part) / len(part)
            self.assertAlmostEqual(rate, overall, delta=0.02)

    def test_no_bank_in_two_parts(self):
        banks = generate_banks(500, seed=42)
        parts = split_banks(banks)
        ids = [bank.bank_id for part in parts for bank in part]
        self.assertEqual(len(ids), len(set(ids)))

    def test_unlabelled_banks_refused(self):
        banks = generate_banks(100, seed=42)
        banks[0].failed = None
        with self.assertRaises(ValueError):
            split_banks(banks)


class TestMetrics(unittest.TestCase):
    def test_perfect_ranking(self):
        result = ranking_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
        self.assertEqual(result["roc_auc"], 1.0)
        self.assertEqual(result["pr_auc"], 1.0)

    def test_confusion_counts(self):
        result = metrics_at_threshold([0, 0, 1, 1], [0.1, 0.9, 0.8, 0.2], 0.5)
        self.assertEqual(result["true_positives"], 1)
        self.assertEqual(result["false_positives"], 1)
        self.assertEqual(result["false_negatives"], 1)
        self.assertEqual(result["true_negatives"], 1)
        self.assertEqual(result["precision"], 0.5)
        self.assertEqual(result["recall"], 0.5)

    def test_threshold_picks_best_f1(self):
        threshold = best_f1_threshold([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
        self.assertGreater(threshold, 0.2)
        self.assertLessEqual(threshold, 0.8)

    def test_calibration_bins_cover_everyone(self):
        rows = calibration_bins([0, 1] * 50, [i / 100 for i in range(100)])
        self.assertEqual(sum(row["banks"] for row in rows), 100)

    def test_risk_bands(self):
        self.assertEqual(risk_band(0.05), "low")
        self.assertEqual(risk_band(0.10), "watch")
        self.assertEqual(risk_band(0.30), "high")
        self.assertEqual(risk_band(0.60), "severe")
        self.assertEqual(risk_band(0.99), "severe")


class TestTrain(unittest.TestCase):
    """One full training run on the sample file, checked end to end.

    This is the slow test. It trains all three candidates with
    cross-validation, the same as the train command.
    """

    @classmethod
    def setUpClass(cls):
        cls.result = train(load_csv(ROOT / "data" / "sample_banks.csv"))
        cls.report = cls.result.report

    def test_all_candidates_compared(self):
        self.assertEqual(
            set(self.report["candidates"]),
            {"logistic_regression", "random_forest", "gradient_boosting"},
        )

    def test_winner_is_best_on_validation(self):
        winner = self.report["winner"]
        winner_score = self.report["candidates"][winner]["validation"]["pr_auc"]
        for info in self.report["candidates"].values():
            self.assertGreaterEqual(winner_score, info["validation"]["pr_auc"])

    def test_test_beats_baseline_by_a_wide_margin(self):
        self.assertGreater(
            self.report["test"]["pr_auc"],
            self.report["test_baseline"]["pr_auc_of_always_prevalence"] + 0.3,
        )
        self.assertLess(
            self.report["test"]["brier"],
            self.report["test_baseline"]["brier_of_always_prevalence"],
        )

    def test_threshold_comes_from_validation_range(self):
        self.assertGreaterEqual(self.result.threshold, 0.05)
        self.assertLessEqual(self.result.threshold, 0.90)

    def test_importance_covers_every_feature(self):
        features = [row["feature"] for row in self.report["permutation_importance_validation"]]
        self.assertEqual(len(features), 10)
        self.assertEqual(len(set(features)), 10)

    def test_model_predicts_probabilities(self):
        banks = load_csv(ROOT / "data" / "score_input.csv", require_label=False)
        probabilities = self.result.model.predict_proba([b.vector() for b in banks])[:, 1]
        for probability in probabilities:
            self.assertGreaterEqual(probability, 0.0)
            self.assertLessEqual(probability, 1.0)
        by_id = {bank.bank_id: p for bank, p in zip(banks, probabilities)}
        self.assertGreater(by_id["WEAK-01"], by_id["STRONG-01"])


if __name__ == "__main__":
    unittest.main()
