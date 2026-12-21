import csv
import tempfile
import unittest
from pathlib import Path

from bank_failure_prediction.data import (
    FEATURES,
    generate_banks,
    load_csv,
    true_failure_probability,
    validate_features,
    write_csv,
)

ROOT = Path(__file__).resolve().parent.parent


def typical_features():
    return {
        "cet1_ratio_pct": 12.0,
        "leverage_ratio_pct": 6.0,
        "npl_ratio_pct": 2.0,
        "loan_growth_pct": 6.0,
        "deposit_outflow_pct": 0.0,
        "liquid_assets_pct": 22.0,
        "roa_pct": 0.9,
        "cost_income_pct": 58.0,
        "wholesale_funding_pct": 18.0,
        "cre_exposure_pct": 18.0,
    }


class TestGenerate(unittest.TestCase):
    def test_deterministic_with_seed(self):
        first = generate_banks(50, seed=7)
        second = generate_banks(50, seed=7)
        self.assertEqual([b.features for b in first], [b.features for b in second])
        self.assertEqual([b.failed for b in first], [b.failed for b in second])

    def test_different_seed_differs(self):
        self.assertNotEqual(
            [b.features for b in generate_banks(20, seed=1)],
            [b.features for b in generate_banks(20, seed=2)],
        )

    def test_labels_are_binary_and_both_present(self):
        banks = generate_banks(500, seed=42)
        labels = {bank.failed for bank in banks}
        self.assertEqual(labels, {0, 1})

    def test_failure_rate_is_a_minority_but_learnable(self):
        banks = generate_banks(1500, seed=42)
        rate = sum(bank.failed for bank in banks) / len(banks)
        self.assertGreater(rate, 0.05)
        self.assertLess(rate, 0.30)

    def test_generated_ratios_are_in_range(self):
        for bank in generate_banks(200, seed=3):
            validate_features(bank.features)

    def test_count_must_be_positive(self):
        with self.assertRaises(ValueError):
            generate_banks(0)

    def test_weaker_bank_has_higher_true_probability(self):
        strong = typical_features()
        strong["cet1_ratio_pct"] = 18.0
        strong["npl_ratio_pct"] = 0.5
        weak = typical_features()
        weak["cet1_ratio_pct"] = 6.0
        weak["npl_ratio_pct"] = 9.0
        self.assertLess(
            true_failure_probability(strong, 0.0),
            true_failure_probability(weak, 0.0),
        )

    def test_hidden_weakness_raises_probability(self):
        features = typical_features()
        self.assertLess(
            true_failure_probability(features, -1.0),
            true_failure_probability(features, 1.0),
        )


class TestLoadCsv(unittest.TestCase):
    def test_sample_file_loads(self):
        banks = load_csv(ROOT / "data" / "sample_banks.csv")
        self.assertEqual(len(banks), 1500)
        self.assertTrue(all(bank.failed in (0, 1) for bank in banks))

    def test_score_input_loads_without_label(self):
        banks = load_csv(ROOT / "data" / "score_input.csv", require_label=False)
        self.assertEqual(len(banks), 6)
        self.assertTrue(all(bank.failed is None for bank in banks))

    def test_round_trip(self):
        banks = generate_banks(30, seed=5)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "banks.csv"
            write_csv(banks, path)
            loaded = load_csv(path)
        self.assertEqual([b.bank_id for b in loaded], [b.bank_id for b in banks])
        self.assertEqual([b.failed for b in loaded], [b.failed for b in banks])
        for original, copy in zip(banks, loaded):
            for name in FEATURES:
                self.assertAlmostEqual(original.features[name], copy.features[name], places=2)

    def _write(self, tmp, rows, header=None):
        path = Path(tmp) / "bad.csv"
        with path.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(header or ["bank_id", *FEATURES, "failed"])
            writer.writerows(rows)
        return path

    def test_missing_column_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(tmp, [["B1"] + ["1"] * 9 + ["0"]],
                                header=["bank_id", *FEATURES[:-1], "failed"])
            with self.assertRaises(ValueError):
                load_csv(path)

    def test_non_number_refused(self):
        row = ["B1"] + ["1"] * 10 + ["0"]
        row[1] = "high"
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                load_csv(self._write(tmp, [row]))

    def test_out_of_range_refused(self):
        row = ["B1", "99"] + ["1"] * 9 + ["0"]
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                load_csv(self._write(tmp, [row]))

    def test_bad_label_refused(self):
        row = ["B1"] + ["10", "5", "2", "5", "0", "20", "1", "55", "15", "15"] + ["2"]
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                load_csv(self._write(tmp, [row]))

    def test_duplicate_id_refused(self):
        row = ["B1"] + ["10", "5", "2", "5", "0", "20", "1", "55", "15", "15"] + ["0"]
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                load_csv(self._write(tmp, [row, row]))


class TestValidate(unittest.TestCase):
    def test_missing_feature_refused(self):
        features = typical_features()
        del features["cet1_ratio_pct"]
        with self.assertRaises(ValueError):
            validate_features(features)

    def test_nan_refused(self):
        features = typical_features()
        features["npl_ratio_pct"] = float("nan")
        with self.assertRaises(ValueError):
            validate_features(features)


if __name__ == "__main__":
    unittest.main()
