"""Training and evaluation, done in the proper order.

Split first (stratified train / validation / test), cross-validate on the
training part only, pick the model and the alert threshold on validation,
refit the winner on train plus validation, and touch the test set once at
the end. The test score is reported as it comes out, good or bad.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data import FEATURES, Bank

SEED = 42


def _candidates() -> dict[str, object]:
    return {
        # C is picked by inner cross-validation on the training part.
        # No class weighting: it helped ranking slightly in early runs but
        # pushed every probability far too high, and a risk score that is
        # badly calibrated is worse than useless.
        "logistic_regression": GridSearchCV(
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("model", LogisticRegression(max_iter=2000, random_state=SEED)),
                ]
            ),
            param_grid={"model__C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]},
            scoring="average_precision",
            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED),
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=400,
            min_samples_leaf=5,
            random_state=SEED,
            n_jobs=-1,
        ),
        "gradient_boosting": HistGradientBoostingClassifier(
            learning_rate=0.06,
            max_iter=250,
            max_leaf_nodes=15,
            min_samples_leaf=20,
            random_state=SEED,
        ),
    }


def metrics_at_threshold(y_true, probabilities, threshold: float) -> dict:
    predicted = (np.asarray(probabilities) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 4),
        "precision": round(float(precision_score(y_true, predicted, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, predicted, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, predicted, zero_division=0)), 4),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_negatives": int(tn),
    }


def ranking_metrics(y_true, probabilities) -> dict:
    return {
        "roc_auc": round(float(roc_auc_score(y_true, probabilities)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probabilities)), 4),
        "brier": round(float(brier_score_loss(y_true, probabilities)), 4),
    }


def best_f1_threshold(y_true, probabilities) -> float:
    """Pick the alert threshold on validation data only."""
    best_threshold, best_f1 = 0.5, -1.0
    for threshold in np.arange(0.05, 0.91, 0.01):
        predicted = (np.asarray(probabilities) >= threshold).astype(int)
        score = f1_score(y_true, predicted, zero_division=0)
        if score > best_f1:
            best_threshold, best_f1 = float(threshold), float(score)
    return round(best_threshold, 2)


def calibration_bins(y_true, probabilities, bins: int = 5) -> list[dict]:
    y_true = np.asarray(y_true, dtype=float)
    probabilities = np.asarray(probabilities, dtype=float)
    edges = np.quantile(probabilities, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -0.001, 1.001
    rows = []
    for i in range(bins):
        mask = (probabilities > edges[i]) & (probabilities <= edges[i + 1])
        if mask.sum() == 0:
            continue
        rows.append(
            {
                "bin": i + 1,
                "banks": int(mask.sum()),
                "mean_predicted": round(float(probabilities[mask].mean()), 4),
                "actual_failure_rate": round(float(y_true[mask].mean()), 4),
            }
        )
    return rows


@dataclass
class TrainingResult:
    model: object
    model_name: str
    threshold: float
    report: dict = field(default_factory=dict)


def split_banks(banks: list[Bank]):
    """Stratified 60 / 20 / 20 split. Returns train, validation, test."""
    if any(bank.failed is None for bank in banks):
        raise ValueError("every bank needs a failed label to train")
    labels = [bank.failed for bank in banks]
    if len(set(labels)) < 2:
        raise ValueError("need both failed and surviving banks to train")
    train_val, test = train_test_split(
        banks, test_size=0.20, stratify=labels, random_state=SEED
    )
    train, validation = train_test_split(
        train_val,
        test_size=0.25,
        stratify=[bank.failed for bank in train_val],
        random_state=SEED,
    )
    return train, validation, test


def _xy(banks: list[Bank]):
    return (
        np.array([bank.vector() for bank in banks], dtype=float),
        np.array([bank.failed for bank in banks], dtype=int),
    )


def train(banks: list[Bank]) -> TrainingResult:
    train_banks, validation_banks, test_banks = split_banks(banks)
    x_train, y_train = _xy(train_banks)
    x_val, y_val = _xy(validation_banks)
    x_test, y_test = _xy(test_banks)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    candidates_report: dict[str, dict] = {}
    fitted: dict[str, object] = {}
    for name, model in _candidates().items():
        cv_scores = cross_val_score(
            model, x_train, y_train, cv=cv, scoring="average_precision", n_jobs=-1
        )
        model.fit(x_train, y_train)
        val_probabilities = model.predict_proba(x_val)[:, 1]
        candidates_report[name] = {
            "cv_pr_auc_mean": round(float(cv_scores.mean()), 4),
            "cv_pr_auc_std": round(float(cv_scores.std()), 4),
            "validation": ranking_metrics(y_val, val_probabilities),
        }
        fitted[name] = model
        if hasattr(model, "best_params_"):
            candidates_report[name]["best_params"] = {
                key.replace("model__", ""): value
                for key, value in model.best_params_.items()
            }

    # Winner by validation PR-AUC. Failures are the minority class, so
    # PR-AUC is the number that matters here, not plain accuracy.
    winner = max(
        candidates_report,
        key=lambda name: candidates_report[name]["validation"]["pr_auc"],
    )
    winner_val_probabilities = fitted[winner].predict_proba(x_val)[:, 1]
    threshold = best_f1_threshold(y_val, winner_val_probabilities)

    # Permutation importance on validation, before the refit, so the test
    # set stays untouched until the final score.
    importance = permutation_importance(
        fitted[winner], x_val, y_val, n_repeats=10, random_state=SEED,
        scoring="average_precision",
    )
    ranked_features = sorted(
        zip(FEATURES, importance.importances_mean),
        key=lambda pair: pair[1],
        reverse=True,
    )

    # Refit the winner on train plus validation, then score test once.
    x_train_val = np.vstack([x_train, x_val])
    y_train_val = np.concatenate([y_train, y_val])
    final_model = _candidates()[winner]
    final_model.fit(x_train_val, y_train_val)
    test_probabilities = final_model.predict_proba(x_test)[:, 1]

    prevalence = float(y_test.mean())
    report = {
        "banks_total": len(banks),
        "failures_total": int(sum(bank.failed for bank in banks)),
        "failure_rate": round(float(np.mean([bank.failed for bank in banks])), 4),
        "split": {
            "train": len(train_banks),
            "validation": len(validation_banks),
            "test": len(test_banks),
        },
        "candidates": candidates_report,
        "winner": winner,
        "winner_refit_on": "train plus validation",
        "alert_threshold_from_validation": threshold,
        "validation_at_threshold": metrics_at_threshold(
            y_val, winner_val_probabilities, threshold
        ),
        "test": ranking_metrics(y_test, test_probabilities),
        "test_at_threshold": metrics_at_threshold(y_test, test_probabilities, threshold),
        "test_at_0_5": metrics_at_threshold(y_test, test_probabilities, 0.5),
        "test_baseline": {
            "pr_auc_of_always_prevalence": round(prevalence, 4),
            "brier_of_always_prevalence": round(
                float(brier_score_loss(y_test, np.full_like(test_probabilities, prevalence))),
                4,
            ),
            "accuracy_of_always_survives": round(1.0 - prevalence, 4),
        },
        "test_calibration_bins": calibration_bins(y_test, test_probabilities),
        "permutation_importance_validation": [
            {"feature": name, "pr_auc_drop": round(float(value), 4)}
            for name, value in ranked_features
        ],
        "feature_medians_train_val": {
            name: round(float(np.median(x_train_val[:, i])), 2)
            for i, name in enumerate(FEATURES)
        },
        "feature_scales_train_val": {
            name: round(float(np.std(x_train_val[:, i])), 2)
            for i, name in enumerate(FEATURES)
        },
    }
    return TrainingResult(
        model=final_model, model_name=winner, threshold=threshold, report=report
    )


def risk_band(probability: float) -> str:
    if probability < 0.10:
        return "low"
    if probability < 0.30:
        return "watch"
    if probability < 0.60:
        return "high"
    return "severe"


def save_result(result: TrainingResult, model_path: Path, metrics_path: Path) -> None:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": result.model,
            "model_name": result.model_name,
            "threshold": result.threshold,
            "features": FEATURES,
            "feature_medians": result.report["feature_medians_train_val"],
            "feature_scales": result.report["feature_scales_train_val"],
        },
        model_path,
    )
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(result.report, indent=2) + "\n", encoding="utf-8")


def load_model(model_path: Path) -> dict:
    if not model_path.exists():
        raise ValueError(f"no trained model at {model_path}. Run the train command first.")
    bundle = joblib.load(model_path)
    if bundle.get("features") != FEATURES:
        raise ValueError("saved model was trained on different features. Retrain it.")
    return bundle
