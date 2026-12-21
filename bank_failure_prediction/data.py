"""Sample data generation and CSV loading.

The sample banks are made up. I generate them from a known risk formula
plus noise, so the model has something real to learn but cannot score
perfectly. Nothing here is a real bank, a real rating, or real supervisory
data.
"""

from __future__ import annotations

import csv
import math
import random
from dataclasses import dataclass
from pathlib import Path

FEATURES = [
    "cet1_ratio_pct",
    "leverage_ratio_pct",
    "npl_ratio_pct",
    "loan_growth_pct",
    "deposit_outflow_pct",
    "liquid_assets_pct",
    "roa_pct",
    "cost_income_pct",
    "wholesale_funding_pct",
    "cre_exposure_pct",
]

# Plain words for reports. Direction is +1 when a higher value usually
# means more risk, -1 when a higher value usually means less risk.
FEATURE_INFO = {
    "cet1_ratio_pct": ("CET1 capital ratio (%)", -1),
    "leverage_ratio_pct": ("Leverage ratio (%)", -1),
    "npl_ratio_pct": ("Non-performing loan ratio (%)", 1),
    "loan_growth_pct": ("Loan growth, year on year (%)", 1),
    "deposit_outflow_pct": ("Deposit outflow, last quarter (%)", 1),
    "liquid_assets_pct": ("Liquid assets (% of assets)", -1),
    "roa_pct": ("Return on assets (%)", -1),
    "cost_income_pct": ("Cost to income ratio (%)", 1),
    "wholesale_funding_pct": ("Wholesale funding (% of funding)", 1),
    "cre_exposure_pct": ("Commercial real estate (% of loans)", 1),
}

# Plausible ranges. Inputs outside these are refused rather than scored,
# because a model should not guess far outside what it was trained on.
RANGES = {
    "cet1_ratio_pct": (0.0, 40.0),
    "leverage_ratio_pct": (0.0, 25.0),
    "npl_ratio_pct": (0.0, 60.0),
    "loan_growth_pct": (-50.0, 100.0),
    "deposit_outflow_pct": (-30.0, 80.0),
    "liquid_assets_pct": (0.0, 90.0),
    "roa_pct": (-10.0, 10.0),
    "cost_income_pct": (10.0, 200.0),
    "wholesale_funding_pct": (0.0, 100.0),
    "cre_exposure_pct": (0.0, 100.0),
}


@dataclass
class Bank:
    bank_id: str
    features: dict[str, float]
    failed: int | None = None

    def vector(self) -> list[float]:
        return [self.features[name] for name in FEATURES]


def _clip(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def true_failure_probability(features: dict[str, float], weakness: float) -> float:
    """The formula the sample data was generated from.

    The weakness term is deliberately not a feature. Real failures also
    turn on things a ratio table does not show, like fraud, a sudden run,
    or one very large borrower. That hidden part caps how well any model
    can do on this data, which is the honest point.
    """
    logit = (
        -3.55
        - 0.30 * (features["cet1_ratio_pct"] - 12.0)
        - 0.18 * (features["leverage_ratio_pct"] - 6.0)
        + 0.42 * (features["npl_ratio_pct"] - 2.5)
        + 0.035 * (features["loan_growth_pct"] - 6.0)
        + 0.075 * features["deposit_outflow_pct"]
        - 0.045 * (features["liquid_assets_pct"] - 22.0)
        - 0.55 * (features["roa_pct"] - 0.9)
        + 0.020 * (features["cost_income_pct"] - 58.0)
        + 0.030 * (features["wholesale_funding_pct"] - 18.0)
        + 0.028 * (features["cre_exposure_pct"] - 18.0)
        + 0.55 * weakness
    )
    return 1.0 / (1.0 + math.exp(-logit))


def generate_banks(count: int = 1500, seed: int = 42) -> list[Bank]:
    """Generate made up banks with correlated ratios and a failure label.

    A hidden weakness score shifts several ratios at once, the way a badly
    run bank tends to be weak in more than one place at the same time.
    """
    if count <= 0:
        raise ValueError("count must be positive")
    rng = random.Random(seed)
    banks: list[Bank] = []
    for i in range(1, count + 1):
        w = rng.gauss(0.0, 1.0)
        cet1 = _clip(rng.gauss(12.0 - 1.6 * w, 2.2), 3.0, 24.0)
        features = {
            "cet1_ratio_pct": round(cet1, 2),
            "leverage_ratio_pct": round(
                _clip(0.45 * cet1 + rng.gauss(0.8 - 0.5 * w, 0.9), 1.5, 14.0), 2
            ),
            "npl_ratio_pct": round(
                _clip(math.exp(rng.gauss(0.75 + 0.45 * w, 0.55)), 0.05, 25.0), 2
            ),
            "loan_growth_pct": round(_clip(rng.gauss(6.0 + 4.0 * w, 8.0), -25.0, 55.0), 2),
            "deposit_outflow_pct": round(_clip(rng.gauss(1.5 * w, 4.0), -15.0, 35.0), 2),
            "liquid_assets_pct": round(_clip(rng.gauss(22.0 - 5.0 * w, 7.0), 2.0, 60.0), 2),
            "roa_pct": round(_clip(rng.gauss(0.9 - 0.55 * w, 0.65), -4.0, 3.5), 2),
            "cost_income_pct": round(_clip(rng.gauss(58.0 + 6.0 * w, 9.0), 25.0, 130.0), 2),
            "wholesale_funding_pct": round(
                _clip(rng.gauss(18.0 + 7.0 * w, 11.0), 0.0, 75.0), 2
            ),
            "cre_exposure_pct": round(_clip(rng.gauss(18.0 + 6.0 * w, 10.0), 0.0, 70.0), 2),
        }
        probability = true_failure_probability(features, w)
        failed = 1 if rng.random() < probability else 0
        banks.append(Bank(bank_id=f"BANK-{i:04d}", features=features, failed=failed))
    return banks


def validate_features(features: dict[str, float], where: str = "input") -> None:
    for name in FEATURES:
        if name not in features:
            raise ValueError(f"{where}: missing {name}")
        value = features[name]
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise ValueError(f"{where}: {name} must be a number")
        if math.isnan(value) or math.isinf(value):
            raise ValueError(f"{where}: {name} must be finite")
        low, high = RANGES[name]
        if not low <= value <= high:
            raise ValueError(
                f"{where}: {name}={value} is outside the plausible range {low} to {high}"
            )


def load_csv(path: str | Path, require_label: bool = True) -> list[Bank]:
    path = Path(path)
    banks: list[Bank] = []
    seen: set[str] = set()
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"{path}: empty file")
        missing = [name for name in FEATURES if name not in reader.fieldnames]
        if missing:
            raise ValueError(f"{path}: missing columns {', '.join(missing)}")
        if require_label and "failed" not in reader.fieldnames:
            raise ValueError(f"{path}: missing column failed")
        for line, row in enumerate(reader, start=2):
            bank_id = (row.get("bank_id") or f"row-{line}").strip()
            if bank_id in seen:
                raise ValueError(f"{path} line {line}: duplicate bank_id {bank_id}")
            seen.add(bank_id)
            features: dict[str, float] = {}
            for name in FEATURES:
                raw = (row.get(name) or "").strip()
                try:
                    features[name] = float(raw)
                except ValueError:
                    raise ValueError(
                        f"{path} line {line}: {name} is not a number: {raw!r}"
                    ) from None
            validate_features(features, where=f"{path} line {line}")
            failed: int | None = None
            if "failed" in reader.fieldnames and (row.get("failed") or "").strip() != "":
                raw_label = row["failed"].strip()
                if raw_label not in {"0", "1"}:
                    raise ValueError(f"{path} line {line}: failed must be 0 or 1")
                failed = int(raw_label)
            elif require_label:
                raise ValueError(f"{path} line {line}: failed is empty")
            banks.append(Bank(bank_id=bank_id, features=features, failed=failed))
    if not banks:
        raise ValueError(f"{path}: no data rows")
    return banks


def write_csv(banks: list[Bank], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["bank_id", *FEATURES, "failed"])
        for bank in banks:
            writer.writerow(
                [bank.bank_id, *[f"{bank.features[name]:.2f}" for name in FEATURES],
                 "" if bank.failed is None else bank.failed]
            )
