"""Command line interface.

Exit code 0 means fine, 2 means bad input. An alert is a finding, not an
error, so scoring a risky bank still exits 0.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .data import Bank, generate_banks, load_csv, validate_features, write_csv
from .model import load_model, save_result, train
from .report import format_scores, score_banks, training_text

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = ROOT / "data" / "sample_banks.csv"
DEFAULT_MODEL = ROOT / "models" / "model.joblib"
DEFAULT_METRICS = ROOT / "models" / "metrics.json"
FORMATS = ["text", "markdown", "csv", "json"]


def _add_format(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--format", choices=FORMATS, default="text")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bank-failure-prediction",
        description="Estimate bank failure risk from capital, asset quality, "
        "liquidity and funding ratios. Sample data only, not a real rating.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="write a fresh made up sample dataset")
    gen.add_argument("--count", type=int, default=1500)
    gen.add_argument("--seed", type=int, default=42)
    gen.add_argument("--out", type=Path, default=DEFAULT_DATA)

    tr = sub.add_parser("train", help="train, validate, test and save the model")
    tr.add_argument("--data", type=Path, default=DEFAULT_DATA)
    tr.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    tr.add_argument("--metrics", type=Path, default=DEFAULT_METRICS)
    _add_format(tr)

    sc = sub.add_parser("score", help="score banks from a CSV file, riskiest first")
    sc.add_argument("--data", type=Path, default=ROOT / "data" / "score_input.csv")
    sc.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    _add_format(sc)

    one = sub.add_parser("score-one", help="score one bank given as JSON")
    one.add_argument("--json", required=True, help="JSON object of the ten ratios")
    one.add_argument("--bank-id", default="ONE-BANK")
    one.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    _add_format(one)

    va = sub.add_parser("validate", help="check a CSV file loads cleanly")
    va.add_argument("--data", type=Path, default=DEFAULT_DATA)
    va.add_argument("--no-label", action="store_true", help="file has no failed column")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "generate":
            banks = generate_banks(count=args.count, seed=args.seed)
            write_csv(banks, args.out)
            failures = sum(bank.failed for bank in banks)
            print(
                f"Wrote {len(banks)} made up banks to {args.out}, "
                f"{failures} failed ({failures / len(banks):.1%})."
            )
        elif args.command == "train":
            result = train(load_csv(args.data))
            save_result(result, args.model, args.metrics)
            if args.format == "json":
                print(json.dumps(result.report, indent=2))
            else:
                print(training_text(result.report))
                print(f"\nSaved model to {args.model} and metrics to {args.metrics}.")
        elif args.command == "score":
            bundle = load_model(args.model)
            rows = score_banks(bundle, load_csv(args.data, require_label=False))
            print(format_scores(rows, bundle["model_name"], bundle["threshold"], args.format))
        elif args.command == "score-one":
            try:
                features = json.loads(args.json)
            except json.JSONDecodeError as error:
                raise ValueError(f"--json is not valid JSON: {error}") from None
            if not isinstance(features, dict):
                raise ValueError("--json must be a JSON object of the ten ratios")
            validate_features(features, where="score-one")
            bundle = load_model(args.model)
            bank = Bank(bank_id=args.bank_id, features={k: float(v) for k, v in features.items()})
            rows = score_banks(bundle, [bank])
            print(format_scores(rows, bundle["model_name"], bundle["threshold"], args.format))
        elif args.command == "validate":
            banks = load_csv(args.data, require_label=not args.no_label)
            if args.no_label:
                print(f"{args.data}: {len(banks)} banks, all ratios in range.")
            else:
                failures = sum(bank.failed for bank in banks)
                print(
                    f"{args.data}: {len(banks)} banks, {failures} failed "
                    f"({failures / len(banks):.1%}), all ratios in range."
                )
    except (ValueError, FileNotFoundError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
