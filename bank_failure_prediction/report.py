"""Plain text, Markdown, CSV and JSON output."""

from __future__ import annotations

import csv
import io
import json

from .data import FEATURE_INFO, Bank
from .model import risk_band


def drivers(bank: Bank, medians: dict[str, float], scales: dict[str, float] | None = None, limit: int = 3) -> list[str]:
    """Say which ratios look worse than the typical bank in training.

    This is a plain comparison against the median, not a causal claim.
    It answers "what looks off here", not "what will cause a failure".
    """
    scored: list[tuple[float, str]] = []
    for name, (label, direction) in FEATURE_INFO.items():
        median = medians[name]
        value = bank.features[name]
        scale = (scales or {}).get(name) or max(abs(median), 1.0)
        worse_by = direction * (value - median) / scale
        if worse_by > 0.25:
            scored.append(
                (worse_by, f"{label} is {value:.2f}, typical bank {median:.2f}")
            )
    scored.sort(reverse=True)
    return [text for _, text in scored[:limit]]


def score_banks(bundle: dict, banks: list[Bank]) -> list[dict]:
    model = bundle["model"]
    threshold = bundle["threshold"]
    medians = bundle["feature_medians"]
    probabilities = model.predict_proba([bank.vector() for bank in banks])[:, 1]
    rows = []
    for bank, probability in zip(banks, probabilities):
        probability = float(probability)
        rows.append(
            {
                "bank_id": bank.bank_id,
                "failure_probability": round(probability, 4),
                "risk_band": risk_band(probability),
                "alert": probability >= threshold,
                "drivers": drivers(bank, medians, bundle.get("feature_scales")),
            }
        )
    rows.sort(key=lambda row: row["failure_probability"], reverse=True)
    return rows


def scores_text(rows: list[dict], model_name: str, threshold: float) -> str:
    lines = [
        f"Model: {model_name}. Alert threshold: {threshold:.2f}.",
        "Probabilities are from a model trained on made up sample data.",
        "They are not a rating of any real bank.",
        "",
        f"{'Bank':<12} {'Prob':>6}  {'Band':<7} {'Alert':<6} What looks worse than typical",
    ]
    for row in rows:
        lines.append(
            f"{row['bank_id']:<12} {row['failure_probability']:>6.3f}  "
            f"{row['risk_band']:<7} {'yes' if row['alert'] else 'no':<6} "
            + ("; ".join(row["drivers"]) if row["drivers"] else "nothing stands out")
        )
    return "\n".join(lines)


def scores_markdown(rows: list[dict], model_name: str, threshold: float) -> str:
    lines = [
        "# Bank failure risk scores",
        "",
        f"Model: {model_name}. Alert threshold: {threshold:.2f}.",
        "",
        "Trained on made up sample data. Not a rating of any real bank.",
        "",
        "| Bank | Probability | Band | Alert | What looks worse than typical |",
        "|---|---:|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['bank_id']} | {row['failure_probability']:.3f} | {row['risk_band']} "
            f"| {'yes' if row['alert'] else 'no'} "
            f"| {'; '.join(row['drivers']) if row['drivers'] else 'nothing stands out'} |"
        )
    return "\n".join(lines)


def scores_csv(rows: list[dict]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["bank_id", "failure_probability", "risk_band", "alert", "drivers"])
    for row in rows:
        writer.writerow(
            [
                row["bank_id"],
                f"{row['failure_probability']:.4f}",
                row["risk_band"],
                "yes" if row["alert"] else "no",
                "; ".join(row["drivers"]),
            ]
        )
    return buffer.getvalue().rstrip("\n")


def format_scores(rows: list[dict], model_name: str, threshold: float, fmt: str) -> str:
    if fmt == "json":
        return json.dumps(
            {"model": model_name, "threshold": threshold, "scores": rows}, indent=2
        )
    if fmt == "csv":
        return scores_csv(rows)
    if fmt == "markdown":
        return scores_markdown(rows, model_name, threshold)
    return scores_text(rows, model_name, threshold)


def training_text(report: dict) -> str:
    split = report["split"]
    test = report["test"]
    at_threshold = report["test_at_threshold"]
    baseline = report["test_baseline"]
    lines = [
        f"Banks: {report['banks_total']} made up sample banks, "
        f"{report['failures_total']} failed ({report['failure_rate']:.1%}).",
        f"Split: {split['train']} train, {split['validation']} validation, "
        f"{split['test']} test, stratified so each part has the same failure rate.",
        "",
        "Candidates (5-fold cross-validation on train, then validation):",
    ]
    for name, info in report["candidates"].items():
        val = info["validation"]
        lines.append(
            f"  {name:<22} CV PR-AUC {info['cv_pr_auc_mean']:.3f} "
            f"(+/- {info['cv_pr_auc_std']:.3f})   validation PR-AUC {val['pr_auc']:.3f}   "
            f"ROC-AUC {val['roc_auc']:.3f}   Brier {val['brier']:.3f}"
        )
    lines += [
        "",
        f"Winner on validation PR-AUC: {report['winner']}. "
        f"Alert threshold from validation: {report['alert_threshold_from_validation']:.2f}.",
        "Refit on train plus validation, then scored on the test set once:",
        f"  Test PR-AUC {test['pr_auc']:.3f} (baseline {baseline['pr_auc_of_always_prevalence']:.3f})",
        f"  Test ROC-AUC {test['roc_auc']:.3f}",
        f"  Test Brier {test['brier']:.3f} (baseline {baseline['brier_of_always_prevalence']:.3f})",
        f"  At the alert threshold: precision {at_threshold['precision']:.3f}, "
        f"recall {at_threshold['recall']:.3f}, F1 {at_threshold['f1']:.3f}.",
        f"  Caught {at_threshold['true_positives']} of "
        f"{at_threshold['true_positives'] + at_threshold['false_negatives']} failures, "
        f"with {at_threshold['false_positives']} false alarms.",
        f"  Saying every bank survives would be "
        f"{baseline['accuracy_of_always_survives']:.1%} accurate and catch nothing, "
        "which is why accuracy is not the headline number.",
        "",
        "What the model leans on (permutation importance on validation, PR-AUC drop):",
    ]
    for item in report["permutation_importance_validation"]:
        label = FEATURE_INFO[item["feature"]][0]
        lines.append(f"  {label:<45} {item['pr_auc_drop']:.3f}")
    lines += ["", "Calibration on test (predicted against actual, by fifths):"]
    for row in report["test_calibration_bins"]:
        lines.append(
            f"  {row['banks']:>4} banks   mean predicted {row['mean_predicted']:.3f}   "
            f"actual failure rate {row['actual_failure_rate']:.3f}"
        )
    return "\n".join(lines)
