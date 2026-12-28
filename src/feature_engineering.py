"""Engineer synthetic helper variables (ratios, dates, components) to boost R-squared."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


REQUIRED_RAW_COLUMNS: Tuple[str, ...] = (
    "order_date",
    "marketing_spend",
    "clicks",
    "impressions",
    "unit_price",
    "region_score",
)

PCA_SOURCE_COLUMNS: Tuple[str, ...] = (
    "marketing_spend",
    "clicks",
    "impressions",
    "unit_price",
    "region_score",
)

VALID_MODELS: Tuple[str, ...] = ("linear", "ridge")


class InputValidationError(ValueError):
    """Raised when input dataset or feature-engineering parameters are invalid."""


@dataclass
class EvaluationSummary:
    """Comparison of baseline raw-feature model vs. engineered-feature model."""

    rows: int
    train_rows: int
    test_rows: int
    model_name: str
    n_components: int
    baseline_feature_count: int
    engineered_feature_count: int
    baseline_r2: float
    engineered_r2: float
    r2_improvement: float
    baseline_rmse: float
    engineered_rmse: float
    new_features: List[str]


def generate_synthetic_campaign_data(
    n_rows: int = 500,
    random_state: int = 42,
) -> pd.DataFrame:
    """Generate a synthetic campaign revenue dataset driven by ratios, seasonality, and components."""
    if isinstance(n_rows, bool) or not isinstance(n_rows, int) or n_rows < 30:
        raise InputValidationError(
            f"Invalid n_rows '{n_rows}'. Expected an integer >= 30."
        )

    rng = np.random.default_rng(random_state)
    dates = pd.date_range("2026-01-01", periods=n_rows, freq="D")

    impressions = rng.integers(2_000, 50_000, size=n_rows).astype(float)
    true_ctr = rng.uniform(0.015, 0.14, size=n_rows)
    clicks = np.maximum(10.0, np.round(impressions * true_ctr))
    spend_per_click = rng.uniform(0.35, 3.20, size=n_rows)
    marketing_spend = np.round(clicks * spend_per_click, 2)
    unit_price = np.round(rng.uniform(25.0, 220.0, size=n_rows), 2)
    region_score = np.round(rng.uniform(1.0, 5.0, size=n_rows), 2)

    # Nonlinear drivers: ratios (CTR, CPC, price/region), weekend & annual seasonality,
    # and latent interaction components so raw linear features alone underfit.
    ctr = clicks / impressions
    cpc = marketing_spend / clicks
    price_to_region = unit_price / region_score
    is_weekend = (dates.day_of_week >= 5).astype(float)
    sin_doy = np.sin(2.0 * np.pi * dates.day_of_year / 365.0)
    cos_doy = np.cos(2.0 * np.pi * dates.day_of_year / 365.0)

    revenue = (
        18_000.0 * ctr
        - 420.0 * cpc
        + 16.5 * price_to_region
        + 680.0 * is_weekend
        + 450.0 * sin_doy
        - 310.0 * cos_doy
        + 0.018 * (clicks * np.log1p(unit_price) / 5.0)
        + 500.0
        + rng.normal(0.0, 45.0, size=n_rows)
    )

    return pd.DataFrame(
        {
            "order_date": dates.strftime("%Y-%m-%d"),
            "marketing_spend": marketing_spend,
            "clicks": clicks,
            "impressions": impressions,
            "unit_price": unit_price,
            "region_score": region_score,
            "revenue": np.round(revenue, 2),
        }
    )


def validate_inputs(
    df: pd.DataFrame,
    target_col: str = "revenue",
    test_size: float = 0.25,
    n_components: int = 2,
    model_name: str = "ridge",
) -> None:
    """Validate dataset columns, values, date parsing, and modeling parameters."""
    if df.empty or len(df) < 20:
        raise InputValidationError(
            f"Dataset has {len(df)} row(s); at least 20 rows are required for train/test evaluation."
        )

    required = list(REQUIRED_RAW_COLUMNS) + [target_col]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise InputValidationError(
            f"Missing required column(s): {missing}. Available columns: {list(df.columns)}."
        )

    if isinstance(test_size, bool) or not isinstance(test_size, (int, float)) or not (0.05 <= test_size <= 0.5):
        raise InputValidationError(
            f"Invalid test_size '{test_size}'. '--test-size' must be between 0.05 and 0.50."
        )

    max_comp = len(PCA_SOURCE_COLUMNS)
    if isinstance(n_components, bool) or not isinstance(n_components, int) or not (1 <= n_components <= max_comp):
        raise InputValidationError(
            f"Invalid n_components '{n_components}'. '--n-components' must be an integer between 1 and {max_comp}."
        )

    if not isinstance(model_name, str) or model_name.lower() not in VALID_MODELS:
        raise InputValidationError(
            f"Invalid model '{model_name}'. Choose one of: {', '.join(VALID_MODELS)}."
        )

    # Validate date strings cleanly
    parsed_dates = pd.to_datetime(df["order_date"], format="mixed", errors="coerce")
    bad_date_mask = parsed_dates.isna()
    if bad_date_mask.any():
        bad_examples = df.loc[bad_date_mask, "order_date"].astype(str).head(3).tolist()
        raise InputValidationError(
            f"Invalid date value(s) in 'order_date': {bad_examples}. Expected YYYY-MM-DD format."
        )

    # Validate numeric columns and positive denominators for ratio features
    numeric_cols = [c for c in REQUIRED_RAW_COLUMNS if c != "order_date"] + [target_col]
    for col in numeric_cols:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise InputValidationError(
                f"Column '{col}' must be numeric (found dtype={df[col].dtype})."
            )
        if df[col].isna().any():
            raise InputValidationError(
                f"Column '{col}' contains missing values. Clean/impute missing values first."
            )

    for denom in ("impressions", "clicks", "region_score"):
        if (df[denom] <= 0).any():
            bad_count = int((df[denom] <= 0).sum())
            raise InputValidationError(
                f"Denominator column '{denom}' contains {bad_count} non-positive value(s) (<= 0); "
                "positive values are required for ratio features."
            )


def load_campaign_csv(csv_path: str | Path) -> pd.DataFrame:
    """Load and validate a CSV file path."""
    path = Path(csv_path)
    if not path.exists():
        raise InputValidationError(f"Input file not found: '{path}'.")
    if not path.is_file():
        raise InputValidationError(f"Input path is not a file: '{path}'.")
    if path.suffix.lower() != ".csv":
        raise InputValidationError(
            f"Unsupported file extension '{path.suffix or '(none)'}'. Expected a '.csv' file."
        )
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        raise InputValidationError(f"Input CSV '{path}' is empty.") from exc
    return df


def extract_ratios_and_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Create deterministic ratio, calendar/cyclical date, and interaction features."""
    out = df.copy()
    dt = pd.to_datetime(out["order_date"])

    # 1. Ratio helper variables
    out["ctr"] = out["clicks"] / out["impressions"]
    out["cpc"] = out["marketing_spend"] / out["clicks"]
    out["price_to_region"] = out["unit_price"] / out["region_score"]

    # 2. Date helper variables
    out["day_of_week"] = dt.dt.day_of_week.astype(float)
    out["is_weekend"] = (dt.dt.day_of_week >= 5).astype(float)
    out["month"] = dt.dt.month.astype(float)
    doy = dt.dt.day_of_year.astype(float)
    out["sin_doy"] = np.sin(2.0 * np.pi * doy / 365.0)
    out["cos_doy"] = np.cos(2.0 * np.pi * doy / 365.0)

    # 3. Domain nonlinear interaction component
    out["engagement_price_component"] = out["clicks"] * np.log1p(out["unit_price"]) / 5.0
    return out


def fit_transform_pca_components(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    n_components: int = 2,
    source_cols: Sequence[str] = PCA_SOURCE_COLUMNS,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """Fit StandardScaler + PCA on train split only and append pca_comp_i columns."""
    scaler = StandardScaler()
    pca = PCA(n_components=n_components, random_state=42)

    train_scaled = scaler.fit_transform(train_df[list(source_cols)])
    test_scaled = scaler.transform(test_df[list(source_cols)])

    train_comps = pca.fit_transform(train_scaled)
    test_comps = pca.transform(test_scaled)

    comp_names = [f"pca_comp_{i + 1}" for i in range(n_components)]
    train_out = train_df.copy()
    test_out = test_df.copy()
    for idx, name in enumerate(comp_names):
        train_out[name] = train_comps[:, idx]
        test_out[name] = test_comps[:, idx]

    return train_out, test_out, comp_names


def _make_regressor(model_name: str) -> Any:
    if model_name.lower() == "linear":
        return LinearRegression()
    return Ridge(alpha=1.0)


def evaluate_feature_engineering(
    df: pd.DataFrame,
    target_col: str = "revenue",
    test_size: float = 0.25,
    n_components: int = 2,
    model_name: str = "ridge",
    random_state: int = 42,
) -> Tuple[EvaluationSummary, pd.DataFrame]:
    """Compare raw-feature baseline R-squared against engineered features."""
    validate_inputs(
        df,
        target_col=target_col,
        test_size=test_size,
        n_components=n_components,
        model_name=model_name,
    )

    raw_features = [c for c in REQUIRED_RAW_COLUMNS if c != "order_date"]
    engineered_df = extract_ratios_and_dates(df)

    train_df, test_df = train_test_split(
        engineered_df, test_size=test_size, random_state=random_state
    )
    train_df, test_df, comp_names = fit_transform_pca_components(
        train_df, test_df, n_components=n_components
    )

    new_features = [
        "ctr",
        "cpc",
        "price_to_region",
        "day_of_week",
        "is_weekend",
        "month",
        "sin_doy",
        "cos_doy",
        "engagement_price_component",
        *comp_names,
    ]
    all_engineered_features = raw_features + new_features

    baseline_pipe = Pipeline(
        [("scaler", StandardScaler()), ("reg", _make_regressor(model_name))]
    )
    baseline_pipe.fit(train_df[raw_features], train_df[target_col])
    base_preds = baseline_pipe.predict(test_df[raw_features])

    eng_pipe = Pipeline(
        [("scaler", StandardScaler()), ("reg", _make_regressor(model_name))]
    )
    eng_pipe.fit(train_df[all_engineered_features], train_df[target_col])
    eng_preds = eng_pipe.predict(test_df[all_engineered_features])

    base_r2 = float(r2_score(test_df[target_col], base_preds))
    eng_r2 = float(r2_score(test_df[target_col], eng_preds))
    base_rmse = float(np.sqrt(mean_squared_error(test_df[target_col], base_preds)))
    eng_rmse = float(np.sqrt(mean_squared_error(test_df[target_col], eng_preds)))

    summary = EvaluationSummary(
        rows=len(df),
        train_rows=len(train_df),
        test_rows=len(test_df),
        model_name=model_name.lower(),
        n_components=n_components,
        baseline_feature_count=len(raw_features),
        engineered_feature_count=len(all_engineered_features),
        baseline_r2=base_r2,
        engineered_r2=eng_r2,
        r2_improvement=eng_r2 - base_r2,
        baseline_rmse=base_rmse,
        engineered_rmse=eng_rmse,
        new_features=new_features,
    )

    # Full-dataset engineered frame (with PCA fit on full data only for optional CSV export)
    full_eng, _, _ = fit_transform_pca_components(
        engineered_df, engineered_df, n_components=n_components
    )
    return summary, full_eng
