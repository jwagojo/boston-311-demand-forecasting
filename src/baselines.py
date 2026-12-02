# Two rule-based baselines. They have no parameters, so nothing is fitted or tuned.
#
# 1. persistence:    prediction = lag_1          (last completed week's count)
# 2. four_week_mean: prediction = rolling_mean_4 (mean of the previous four completed weeks)
#
# Reads   data/processed/features.csv
# Writes  reports/predictions/baseline_predictions.csv
#         reports/metrics/baseline_metrics.csv
#         reports/metrics/baseline_metrics_by_category.csv
#         reports/metrics/baseline_metrics_by_neighborhood.csv
#         reports/metrics/baseline_metrics_citywide.csv
#
# Run from the repository root:  python -m src.baselines

from __future__ import annotations

import sys

import pandas as pd

from . import constants as C
from .metrics import RUN_COLUMNS, citywide_weekly_totals, improvement_pct, score

BASELINES = {"persistence": "lag_1", "four_week_mean": "rolling_mean_4"}
EVALUATED_SPLITS = ["validation", "test"]
PREDICTION_COLUMNS = [
    "run_id", "split", "week_start", "week_end", "neighborhood", "category",
    "approach", "model", "actual_count", "prediction_raw", "prediction",
]


def load_features() -> pd.DataFrame:
    if not C.FEATURES_PATH.exists():
        raise FileNotFoundError(f"{C.FEATURES_PATH} not found. Run `python -m src.build_features` first.")
    return pd.read_csv(C.FEATURES_PATH, parse_dates=["week_start", "week_end"])


def make_predictions(features: pd.DataFrame) -> pd.DataFrame:
    # One row per baseline, group, and target week for the validation and test splits.
    part = features[features["split"].isin(EVALUATED_SPLITS)]
    frames = []
    for model, column in BASELINES.items():
        frame = pd.DataFrame(
            {
                "run_id": f"baseline_{model}",
                "split": part["split"],
                "week_start": part["week_start"],
                "week_end": part["week_end"],
                "neighborhood": part["neighborhood"],
                "category": part["category"],
                "approach": "baseline",
                "model": model,
                "actual_count": part["target"],
                "prediction_raw": part[column].astype(float),
            }
        )
        frame["prediction"] = frame["prediction_raw"].clip(lower=0)  # clipping policy; a no-op for counts
        frames.append(frame)
    predictions = pd.concat(frames, ignore_index=True)[PREDICTION_COLUMNS]

    key = ["run_id", "split", "week_start", "neighborhood", "category"]
    if predictions.duplicated(key).any():
        raise ValueError("Baseline predictions contain duplicate rows")
    if predictions[["actual_count", "prediction_raw", "prediction"]].isna().any().any():
        raise ValueError("Baseline predictions contain missing values")
    return predictions


def overall_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    table = score(predictions, RUN_COLUMNS)
    table.insert(4, "is_baseline", True)
    # Improvement of each baseline relative to persistence, within its split.
    reference = table[table["model"] == "persistence"].set_index("split")["mae"]
    table["mae_improvement_vs_persistence_pct"] = [
        improvement_pct(reference[row.split], row.mae) for row in table.itertuples()
    ]
    return table


def write_csv(frame: pd.DataFrame, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


def main() -> int:
    try:
        features = load_features()
        predictions = make_predictions(features)
    except (FileNotFoundError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    overall = overall_metrics(predictions)
    by_category = score(predictions, RUN_COLUMNS + ["category"])
    by_neighborhood = score(predictions, RUN_COLUMNS + ["neighborhood"])
    citywide = score(citywide_weekly_totals(predictions), RUN_COLUMNS)

    write_csv(predictions, C.BASELINE_PREDICTIONS_PATH)
    write_csv(overall, C.BASELINE_METRICS_PATH)
    write_csv(by_category, C.BASELINE_METRICS_BY_CATEGORY_PATH)
    write_csv(by_neighborhood, C.BASELINE_METRICS_BY_NEIGHBORHOOD_PATH)
    write_csv(citywide, C.BASELINE_METRICS_CITYWIDE_PATH)

    show = ["split", "model", "n_rows", "mae", "rmse", "mean_signed_error", "fraction_underpredicted"]
    print("Baselines (requests per neighborhood/category/week):")
    print(overall[show + ["mae_improvement_vs_persistence_pct"]].round(3).to_string(index=False))
    print("\nBy category (MAE):")
    print(by_category.pivot_table(index=["split", "model"], columns="category", values="mae").round(3))
    print("\nCitywide weekly totals per category (requests per category per week):")
    print(citywide[["split", "model", "n_rows", "mae", "rmse"]].round(2).to_string(index=False))
    print(f"\nWrote {len(predictions):,} prediction rows and 4 metric tables under reports/")
    return 0


if __name__ == "__main__":
    sys.exit(main())