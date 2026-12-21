import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from bank_failure_prediction.cli import main
from bank_failure_prediction.data import Bank
from bank_failure_prediction.report import drivers, format_scores

ROOT = Path(__file__).resolve().parent.parent


def run_cli(argv):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main(argv)
    return code, out.getvalue(), err.getvalue()


class TestCli(unittest.TestCase):
    def test_validate_sample(self):
        code, out, _ = run_cli(["validate"])
        self.assertEqual(code, 0)
        self.assertIn("1500 banks", out)

    def test_validate_score_input(self):
        code, out, _ = run_cli(
            ["validate", "--data", str(ROOT / "data" / "score_input.csv"), "--no-label"]
        )
        self.assertEqual(code, 0)
        self.assertIn("6 banks", out)

    def test_missing_file_is_exit_2(self):
        code, _, err = run_cli(["validate", "--data", str(ROOT / "data" / "nope.csv")])
        self.assertEqual(code, 2)
        self.assertIn("Error", err)

    def test_score_without_model_is_exit_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, _, err = run_cli(["score", "--model", str(Path(tmp) / "none.joblib")])
        self.assertEqual(code, 2)
        self.assertIn("train", err)

    def test_generate_writes_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "out.csv"
            code, out, _ = run_cli(["generate", "--count", "40", "--out", str(path)])
            self.assertEqual(code, 0)
            self.assertIn("40 made up banks", out)
            self.assertTrue(path.exists())

    def test_score_one_bad_json_is_exit_2(self):
        code, _, _ = run_cli(["score-one", "--json", "not json"])
        self.assertEqual(code, 2)

    def test_score_one_missing_ratio_is_exit_2(self):
        code, _, err = run_cli(["score-one", "--json", '{"cet1_ratio_pct": 12}'])
        self.assertEqual(code, 2)
        self.assertIn("missing", err)


class TestReport(unittest.TestCase):
    def _bank(self):
        return Bank(
            bank_id="X1",
            features={
                "cet1_ratio_pct": 6.0,
                "leverage_ratio_pct": 3.0,
                "npl_ratio_pct": 9.0,
                "loan_growth_pct": 20.0,
                "deposit_outflow_pct": 10.0,
                "liquid_assets_pct": 8.0,
                "roa_pct": -1.0,
                "cost_income_pct": 90.0,
                "wholesale_funding_pct": 50.0,
                "cre_exposure_pct": 45.0,
            },
        )

    def _medians(self):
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

    def test_drivers_name_the_bad_ratios(self):
        found = drivers(self._bank(), self._medians())
        self.assertTrue(found)
        self.assertLessEqual(len(found), 3)

    def test_healthy_bank_has_no_drivers(self):
        bank = self._bank()
        bank.features = self._medians()
        self.assertEqual(drivers(bank, self._medians()), [])

    def test_format_scores_all_formats(self):
        rows = [
            {
                "bank_id": "X1",
                "failure_probability": 0.9,
                "risk_band": "severe",
                "alert": True,
                "drivers": ["CET1 capital ratio (%) is 6.00, typical bank 12.00"],
            }
        ]
        self.assertIn("X1", format_scores(rows, "logistic_regression", 0.28, "text"))
        self.assertIn("| X1 |", format_scores(rows, "logistic_regression", 0.28, "markdown"))
        self.assertIn("bank_id", format_scores(rows, "logistic_regression", 0.28, "csv"))
        parsed = json.loads(format_scores(rows, "logistic_regression", 0.28, "json"))
        self.assertEqual(parsed["scores"][0]["bank_id"], "X1")


if __name__ == "__main__":
    unittest.main()
