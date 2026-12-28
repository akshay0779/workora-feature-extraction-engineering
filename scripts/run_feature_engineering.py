"""CLI to engineer synthetic features (ratios, dates, components) and measure R-squared lift."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.feature_engineering import (
    VALID_MODELS,
    InputValidationError,
    evaluate_feature_engineering,
    generate_synthetic_campaign_data,
    load_campaign_csv,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Engineer synthetic ratios, date features, and PCA/interaction components "
            "to improve model R-squared."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Optional input CSV path (defaults to built-in synthetic campaign dataset).",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=500,
        help="Rows to generate when --input is omitted (default: 500).",
    )
    parser.add_argument(
        "--target",
        default="revenue",
        help="Target column name (default: revenue).",
    )
    parser.add_argument(
        "--n-components",
        type=int,
        default=2,
        help="Number of PCA components to extract (1..5, default: 2).",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.25,
        help="Test split fraction between 0.05 and 0.50 (default: 0.25).",
    )
    parser.add_argument(
        "--model",
        default="ridge",
        help=f"Regression estimator ({', '.join(VALID_MODELS)}, default: ridge).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output CSV path for engineered dataset.",
    )
    return parser


def main(argv: List[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.input is not None:
            df = load_campaign_csv(args.input)
            source_label = str(args.input)
        else:
            df = generate_synthetic_campaign_data(n_rows=args.rows)
            source_label = f"synthetic_campaign_data ({args.rows} rows)"

        summary, full_engineered = evaluate_feature_engineering(
            df,
            target_col=args.target,
            test_size=args.test_size,
            n_components=args.n_components,
            model_name=args.model,
        )

        if args.out is not None:
            if args.out.suffix.lower() != ".csv":
                raise InputValidationError(
                    f"Invalid output path '{args.out}'. Expected a '.csv' filename."
                )
            args.out.parent.mkdir(parents=True, exist_ok=True)
            full_engineered.to_csv(args.out, index=False)
    except InputValidationError as exc:
        print(f"[INPUT ERROR] {exc}", file=sys.stderr)
        return 2

    print(f"Dataset          : {source_label}")
    print(f"Split / Model    : train={summary.train_rows}, test={summary.test_rows}, model={summary.model_name}")
    print(f"Engineered cols  : {', '.join(summary.new_features)}")
    print()
    print(f"  {'Pipeline':<24} {'Features':<10} {'Test R^2':<12} {'Test RMSE':<12}")
    print("  " + "-" * 58)
    print(
        f"  {'Baseline (raw only)':<24} {summary.baseline_feature_count:<10} "
        f"{summary.baseline_r2:<12.4f} {summary.baseline_rmse:<12.2f}"
    )
    print(
        f"  {'Engineered (all)':<24} {summary.engineered_feature_count:<10} "
        f"{summary.engineered_r2:<12.4f} {summary.engineered_rmse:<12.2f}"
    )
    print()
    print(f"R^2 Improvement  : +{summary.r2_improvement:.4f}")
    if args.out is not None:
        print(f"Exported CSV     : {args.out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
