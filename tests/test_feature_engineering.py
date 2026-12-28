"""Automated tests for feature extraction (ratios, dates, components), R^2 lift, and input checks."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_feature_engineering import main as cli_main
from src.feature_engineering import (
    InputValidationError,
    evaluate_feature_engineering,
    extract_ratios_and_dates,
    fit_transform_pca_components,
    generate_synthetic_campaign_data,
    load_campaign_csv,
)


class TestFeatureExtractionEngineering(unittest.TestCase):
    """Test main feature extraction cases, R-squared improvement, and input validation."""

    def setUp(self) -> None:
        self.df = generate_synthetic_campaign_data(n_rows=400, random_state=42)

    def test_ratio_and_date_features_computed_accurately(self) -> None:
        sample = pd.DataFrame(
            {
                "order_date": ["2026-12-26", "2026-12-28"],  # Saturday (5), Monday (0)
                "marketing_spend": [200.0, 150.0],
                "clicks": [100.0, 50.0],
                "impressions": [2000.0, 1000.0],
                "unit_price": [100.0, 80.0],
                "region_score": [4.0, 2.0],
                "revenue": [1000.0, 750.0],
            }
        )
        out = extract_ratios_and_dates(sample)
        self.assertAlmostEqual(out["ctr"].iloc[0], 0.05)
        self.assertAlmostEqual(out["cpc"].iloc[0], 2.0)
        self.assertAlmostEqual(out["price_to_region"].iloc[0], 25.0)
        self.assertEqual(out["is_weekend"].iloc[0], 1.0)
        self.assertEqual(out["is_weekend"].iloc[1], 0.0)
        self.assertEqual(out["month"].iloc[0], 12.0)

    def test_pca_components_fit_on_train_and_transform_test(self) -> None:
        train = self.df.iloc[:300].copy()
        test = self.df.iloc[300:].copy()
        tr_out, te_out, names = fit_transform_pca_components(train, test, n_components=2)
        self.assertEqual(names, ["pca_comp_1", "pca_comp_2"])
        self.assertIn("pca_comp_1", tr_out.columns)
        self.assertIn("pca_comp_2", te_out.columns)
        self.assertEqual(len(te_out), 100)

    def test_engineered_features_significantly_improve_r2(self) -> None:
        summary, _ = evaluate_feature_engineering(
            self.df, n_components=2, test_size=0.25, model_name="ridge"
        )
        self.assertGreater(summary.engineered_r2, summary.baseline_r2 + 0.25)
        self.assertGreater(summary.engineered_r2, 0.90)
        self.assertLess(summary.engineered_rmse, summary.baseline_rmse)

    def test_invalid_inputs_raise_clear_messages(self) -> None:
        bad_date = self.df.copy()
        bad_date.loc[0, "order_date"] = "not-a-date"
        with self.assertRaises(InputValidationError) as ctx_date:
            evaluate_feature_engineering(bad_date)
        self.assertIn("Invalid date value", str(ctx_date.exception))

        zero_denom = self.df.copy()
        zero_denom.loc[1, "impressions"] = 0.0
        with self.assertRaises(InputValidationError) as ctx_denom:
            evaluate_feature_engineering(zero_denom)
        self.assertIn("non-positive", str(ctx_denom.exception))

        missing_col = self.df.drop(columns=["clicks"])
        with self.assertRaises(InputValidationError) as ctx_col:
            evaluate_feature_engineering(missing_col)
        self.assertIn("Missing required column", str(ctx_col.exception))

        with self.assertRaises(InputValidationError) as ctx_comp:
            evaluate_feature_engineering(self.df, n_components=9)
        self.assertIn("Invalid n_components", str(ctx_comp.exception))

        with self.assertRaises(InputValidationError) as ctx_split:
            evaluate_feature_engineering(self.df, test_size=0.9)
        self.assertIn("Invalid test_size", str(ctx_split.exception))

        with self.assertRaises(InputValidationError) as ctx_model:
            evaluate_feature_engineering(self.df, model_name="xgboost")
        self.assertIn("Invalid model", str(ctx_model.exception))

    def test_invalid_csv_path_raises_clear_message(self) -> None:
        with self.assertRaises(InputValidationError) as ctx_missing:
            load_campaign_csv(ROOT / "data" / "missing.csv")
        self.assertIn("Input file not found", str(ctx_missing.exception))

        with tempfile.TemporaryDirectory() as tmpdir:
            bad_ext = Path(tmpdir) / "data.json"
            bad_ext.write_text("{}", encoding="utf-8")
            with self.assertRaises(InputValidationError) as ctx_ext:
                load_campaign_csv(bad_ext)
            self.assertIn("Unsupported file extension", str(ctx_ext.exception))

    def test_cli_valid_and_invalid_exit_codes(self) -> None:
        rc_ok = cli_main(["--rows", "300", "--n-components", "2", "--model", "ridge"])
        self.assertEqual(rc_ok, 0)

        rc_bad_comp = cli_main(["--n-components", "99"])
        self.assertEqual(rc_bad_comp, 2)

        rc_bad_rows = cli_main(["--rows", "5"])
        self.assertEqual(rc_bad_rows, 2)

    def test_readme_documents_how_to_run(self) -> None:
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        for token in ["run_feature_engineering.py", "--n-components", "unittest"]:
            self.assertIn(token, readme)


if __name__ == "__main__":
    unittest.main()
