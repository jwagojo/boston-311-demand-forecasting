# Held-out evaluation on the 2025 test year.
#
# Scores, once, the models saved by src.train (Approach A) and src.citywide (Approach B) on the
# TEST split, next to the two baselines. Nothing is fitted or tuned here: the saved models were
# refit on 2011-2024 and are only loaded and asked to predict. Do not change a model after
# looking at these numbers.
#
# Reads   data/processed/features.csv, data/processed/weekly_counts.csv
#         models/approach_a_<family>.joblib, models/approach_b_<family>.joblib, models/model_metadata.json
# Writes  reports/predictions/test_predictions.csv
#         reports/metrics/test_metrics.csv                 (every model, overall)
#         reports/metrics/test_metrics_by_category.csv
#         reports/metrics/test_metrics_by_neighborhood.csv
#         reports/metrics/test_metrics_citywide.csv        (citywide weekly totals per category)
#         reports/metrics/test_comparison.csv              (paired week-bootstrap intervals)
#
# Run from the repository root:  python -m src.evaluate

from __future__ import annotations

import json
import sys

import joblib
import pandas as pd

from . import baselines as BL
from . import build_features as B
from . import citywide as W
from . import constants as C
from . import train as T
from .metrics import RUN_COLUMNS, citywide_weekly_totals, improvement_pct, score

SPLIT = "test"


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def load_metadata() -> dict:
    if not C.MODEL_METADATA_PATH.exists():
        raise FileNotFoundError(
            f"{C.MODEL_METADATA_PATH} not found. Run `python -m src.train` and `python -m src.citywide` first."
        )
    metadata = json.loads(C.MODEL_METADATA_PATH.read_text())
    missing = [section for section in ["approach_a", "approach_b"] if section not in metadata]
    if missing:
        raise ValueError(f"model_metadata.json has no section(s) {missing}; rerun the matching training script.")
    return metadata


def load_model(path):
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Rerun the training script that saves it.")
    return joblib.load(path)


# ----------------------------------------------------------------------------
# Predictions (no fitting)
# ----------------------------------------------------------------------------
def baseline_predictions(features: pd.DataFrame) -> pd.DataFrame:
    predictions = BL.make_predictions(features)
    return predictions[predictions["split"] == SPLIT].reset_index(drop=True)


def approach_a_predictions(features: pd.DataFrame, metadata: dict) -> pd.DataFrame:
    rows = features[features["split"] == SPLIT]
    frames = []
    for family, info in metadata["approach_a"]["selected"].items():
        pipeline = load_model(C.approach_a_model_path(family))
        raw = pipeline.predict(rows[T.MODEL_INPUT_COLUMNS])
        frames.append(T.prediction_frame(rows, info["run_id"], family, raw))
    return pd.concat(frames, ignore_index=True)


def approach_b_predictions(features: pd.DataFrame, panel: pd.DataFrame, metadata: dict) -> pd.DataFrame:
    # Citywide forecast per category, allocated with the shares saved alongside each model.
    rows = features[features["split"] == SPLIT]
    city_features = B.build_features(W.citywide_panel(panel))
    city_rows = city_features[city_features["split"] == SPLIT]
    frames = []
    for family, info in metadata["approach_b"]["selected"].items():
        bundle = load_model(C.approach_b_model_path(family))
        raw = bundle["pipeline"].predict(city_rows[bundle["input_columns"]])
        frames.append(W.allocate(rows, city_rows, raw, bundle["shares"], info["run_id"], family))
    return pd.concat(frames, ignore_index=True)


# ----------------------------------------------------------------------------
# Scoring
# ----------------------------------------------------------------------------
def overall_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    table = score(predictions, RUN_COLUMNS)
    table.insert(4, "is_baseline", table["approach"] == "baseline")
    reference = table[table["approach"] == "baseline"].set_index("model")["mae"]
    for name, mae in reference.items():
        table[f"mae_improvement_vs_{name}_pct"] = [improvement_pct(mae, value) for value in table["mae"]]
    return table.sort_values("mae", kind="stable").reset_index(drop=True)


def comparisons(predictions: pd.DataFrame, metadata: dict) -> pd.DataFrame:
    # Paired week-bootstrap of MAE(reference) - MAE(model): positive means the model is better.
    frames = {run_id: W._normalize(frame) for run_id, frame in predictions.groupby("run_id", sort=False)}
    a_champion = metadata["approach_a"]["champion"]["run_id"]
    b_champion = metadata["approach_b"]["champion"]["run_id"]
    pairs = [
        (a_champion, "baseline_four_week_mean"),
        (a_champion, "baseline_persistence"),
        (b_champion, "baseline_four_week_mean"),
        (a_champion, b_champion),
    ]
    rows = []
    for model, reference in pairs:
        gain, low, high = W.paired_week_bootstrap(frames[reference], frames[model])
        mae_model = float(score(frames[model], ["run_id"])["mae"].iloc[0])
        mae_reference = float(score(frames[reference], ["run_id"])["mae"].iloc[0])
        rows.append(
            {
                "model": model,
                "reference": reference,
                "mae_model": mae_model,
                "mae_reference": mae_reference,
                "improvement_pct": improvement_pct(mae_reference, mae_model),
                "mae_gain": gain,
                "ci_low": low,
                "ci_high": high,
            }
        )
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
def main() -> int:
    try:
        features = BL.load_features()
        panel = W.load_panel()
        metadata = load_metadata()
        if not (features["split"] == SPLIT).any():
            raise ValueError("The feature table has no test rows; rerun `python -m src.build_features`.")
        predictions = pd.concat(
            [
                baseline_predictions(features),
                approach_a_predictions(features, metadata),
                approach_b_predictions(features, panel, metadata),
            ],
            ignore_index=True,
        )
    except (FileNotFoundError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    key = ["run_id", "week_start", "neighborhood", "category"]
    if predictions.duplicated(key).any():
        print("ERROR: duplicate test predictions", file=sys.stderr)
        return 1

    overall = overall_metrics(predictions)
    by_category = score(predictions, RUN_COLUMNS + ["category"])
    by_neighborhood = score(predictions, RUN_COLUMNS + ["neighborhood"])
    citywide = score(citywide_weekly_totals(predictions), RUN_COLUMNS)
    comparison = comparisons(predictions, metadata)

    BL.write_csv(predictions, C.TEST_PREDICTIONS_PATH)
    BL.write_csv(overall, C.TEST_METRICS_PATH)
    BL.write_csv(by_category, C.TEST_METRICS_BY_CATEGORY_PATH)
    BL.write_csv(by_neighborhood, C.TEST_METRICS_BY_NEIGHBORHOOD_PATH)
    BL.write_csv(citywide, C.TEST_METRICS_CITYWIDE_PATH)
    BL.write_csv(comparison, C.TEST_COMPARISON_PATH)

    first, last = predictions["week_start"].min().date(), predictions["week_start"].max().date()
    print(f"Test year {first} .. {last} (requests per neighborhood/category/week):")
    columns = ["run_id", "approach", "n_rows", "mae", "rmse", "mean_signed_error"]
    columns += [c for c in overall.columns if c.startswith("mae_improvement")]
    print(overall[columns].round(3).to_string(index=False))
    print("\nBy category (MAE):")
    print(by_category.pivot_table(index="run_id", columns="category", values="mae").round(3).to_string())
    print("\nCitywide weekly totals per category (MAE):")
    print(citywide.set_index("run_id")["mae"].round(2).sort_values().to_string())
    print("\nPaired comparisons (mae_gain > 0 means `model` beats `reference`; 95% week-bootstrap interval):")
    print(comparison.round(3).to_string(index=False))
    print(f"\nWrote {len(predictions):,} prediction rows and 5 metric tables under reports/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
