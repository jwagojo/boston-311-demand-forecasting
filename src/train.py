# Approach A: pooled neighborhood-history models (linear regression, random forest, gradient boosting).
#
# Steps
# 1. Fit every configuration in each family's grid on the TRAIN split; score on VALIDATION.
# 2. Select the lowest-validation-MAE configuration per family (ties -> first in grid order)
#    and the champion family (lowest validation MAE overall).
# 3. Refit each selected configuration on TRAIN + VALIDATION and save it with joblib.
#
# The test split is never read for fitting or selection. Held-out scoring happens in src.evaluate.
#
# Reads   data/processed/features.csv
# Writes  reports/metrics/approach_a_validation_search.csv      (every configuration tried)
#         reports/metrics/approach_a_validation_metrics.csv     (selected configuration per family)
#         reports/metrics/approach_a_validation_by_category.csv
#         reports/metrics/approach_a_validation_by_neighborhood.csv
#         reports/predictions/approach_a_validation_predictions.csv
#         models/approach_a_<family>.joblib                     (refit on 2011-2024)
#         models/model_metadata.json                            (merged; section "approach_a")
#
# Run from the repository root:  python -m src.train

from __future__ import annotations

import hashlib
import itertools
import json
import sys
import time
from importlib import metadata

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from . import build_features as B
from . import constants as C
from .baselines import PREDICTION_COLUMNS, load_features, write_csv
from .metrics import RUN_COLUMNS, improvement_pct, score

APPROACH = "A_neighborhood"
GRIDS = {
    "linear_regression": {},  # one ordinary least-squares configuration
    "random_forest": C.RANDOM_FOREST_GRID,
    "gradient_boosting": C.GRADIENT_BOOSTING_GRID,
}
MODEL_INPUT_COLUMNS = B.GROUP_COLUMNS + B.FEATURE_COLUMNS


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------
def expand_grid(grid: dict) -> list[dict]:
    # All combinations of a grid, in a stable order. An empty grid is one default configuration.
    if not grid:
        return [{}]
    keys = list(grid)
    return [dict(zip(keys, values)) for values in itertools.product(*(grid[k] for k in keys))]


def make_estimator(family: str, params: dict):
    if family == "linear_regression":
        return LinearRegression(**params)
    if family == "random_forest":
        return RandomForestRegressor(random_state=C.SEED, n_jobs=-1, **params)
    if family == "gradient_boosting":
        return GradientBoostingRegressor(random_state=C.SEED, **params)
    raise ValueError(f"Unknown model family: {family}")


def make_pipeline(family: str, params: dict) -> Pipeline:
    # One-hot neighborhood and category plus the numeric features, then the estimator.
    #
    # The vocabulary is fixed from constants and unknown labels raise an error instead of
    # silently becoming an existing group. Linear regression drops one level per variable
    # (full rank with an intercept); the tree models keep every level.
    encoder = OneHotEncoder(
        categories=[C.NEIGHBORHOODS, B.CATEGORY_KEYS],
        drop="first" if family == "linear_regression" else None,
        handle_unknown="error",
        sparse_output=False,
    )
    preprocessing = ColumnTransformer(
        [("categorical", encoder, B.GROUP_COLUMNS), ("numeric", "passthrough", B.FEATURE_COLUMNS)],
        remainder="drop",
    )
    return Pipeline([("preprocess", preprocessing), ("model", make_estimator(family, params))])


# ----------------------------------------------------------------------------
# Predictions and scoring
# ----------------------------------------------------------------------------
def prediction_frame(rows: pd.DataFrame, run_id: str, family: str, raw: np.ndarray, approach: str = APPROACH) -> pd.DataFrame:
    # Row-level predictions in the project's output contract. Raw values are kept; negatives are clipped.
    raw = np.asarray(raw, dtype=float)
    frame = pd.DataFrame(
        {
            "run_id": run_id,
            "split": rows["split"].to_numpy(),
            "week_start": rows["week_start"].to_numpy(),
            "week_end": rows["week_end"].to_numpy(),
            "neighborhood": rows["neighborhood"].to_numpy(),
            "category": rows["category"].to_numpy(),
            "approach": approach,
            "model": family,
            "actual_count": rows["target"].to_numpy(),
            "prediction_raw": raw,
            "prediction": np.clip(raw, 0, None) if C.CLIP_NEGATIVE_PREDICTIONS else raw,
        }
    )
    return frame[PREDICTION_COLUMNS]


def run_search(features: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    # Fit every configuration on train, score on validation. Returns the log and per-run predictions.
    fit_rows = features[features["split"] == "train"]
    validation_rows = features[features["split"] == "validation"]
    if fit_rows.empty or validation_rows.empty:
        raise ValueError("Train or validation rows are missing from the feature table")

    log_rows, frames = [], {}
    for family, grid in GRIDS.items():
        for number, params in enumerate(expand_grid(grid), start=1):
            run_id = f"A_{family}_{number:02d}"
            started = time.perf_counter()
            pipeline = make_pipeline(family, params).fit(fit_rows[MODEL_INPUT_COLUMNS], fit_rows["target"])
            seconds = time.perf_counter() - started

            frame = prediction_frame(validation_rows, run_id, family, pipeline.predict(validation_rows[MODEL_INPUT_COLUMNS]))
            result = score(frame, RUN_COLUMNS).iloc[0]
            log_rows.append(
                {
                    "run_id": run_id,
                    "approach": APPROACH,
                    "family": family,
                    "params": json.dumps(params),
                    "fit_split": "train",
                    "n_fit_rows": len(fit_rows),
                    "n_validation_rows": int(result["n_rows"]),
                    "mae": float(result["mae"]),
                    "rmse": float(result["rmse"]),
                    "mean_signed_error": float(result["mean_signed_error"]),
                    "fraction_underpredicted": float(result["fraction_underpredicted"]),
                    "fit_seconds": round(seconds, 2),
                }
            )
            frames[run_id] = frame
            print(f"  {run_id:<26} {json.dumps(params):<62} MAE {result['mae']:.3f}  ({seconds:.1f}s)")
    return pd.DataFrame(log_rows), frames


def select_models(log: pd.DataFrame) -> pd.DataFrame:
    # Flag the best configuration per family (first one on ties) and the overall champion.
    log = log.reset_index(drop=True).copy()
    best_rows = log.groupby("family", sort=False)["mae"].idxmin()  # idxmin keeps the first of tied minima
    log["selected"] = log.index.isin(best_rows)
    champion_id = log.loc[best_rows].sort_values("mae", kind="stable").iloc[0]["run_id"]
    log["champion"] = log["run_id"] == champion_id
    return log


# ----------------------------------------------------------------------------
# Final refit
# ----------------------------------------------------------------------------
def final_fit_rows(features: pd.DataFrame) -> pd.DataFrame:
    # Train + validation only. The test split must never be used to fit.
    rows = features[features["split"].isin(["train", "validation"])]
    if (rows["split"] == "test").any():
        raise ValueError("Test rows leaked into the final fit")
    return rows


def refit_and_save(features: pd.DataFrame, log: pd.DataFrame) -> dict:
    rows = final_fit_rows(features)
    saved = {}
    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for chosen in log[log["selected"]].itertuples():
        params = json.loads(chosen.params)
        pipeline = make_pipeline(chosen.family, params).fit(rows[MODEL_INPUT_COLUMNS], rows["target"])
        path = C.approach_a_model_path(chosen.family)
        joblib.dump(pipeline, path)
        saved[chosen.family] = {
            "run_id": chosen.run_id,
            "params": params,
            "validation_mae": chosen.mae,
            "validation_rmse": chosen.rmse,
            "model_file": str(path.relative_to(C.REPO_ROOT)),
            "refit_rows": len(rows),
            "refit_first_week": str(rows["week_start"].min().date()),
            "refit_last_week": str(rows["week_start"].max().date()),
            "champion": bool(chosen.champion),
            "encoded_feature_names": [str(n) for n in pipeline.named_steps["preprocess"].get_feature_names_out()],
        }
        print(f"  saved {path.name}  (refit on {len(rows):,} rows)")
    return saved


def sha256_of(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_metadata(features: pd.DataFrame, log: pd.DataFrame, saved: dict) -> None:
    # Merge Approach A's section into models/model_metadata.json, keeping any other sections.
    existing = {}
    if C.MODEL_METADATA_PATH.exists():
        existing = json.loads(C.MODEL_METADATA_PATH.read_text())

    train_rows = features[features["split"] == "train"]
    validation_rows = features[features["split"] == "validation"]
    champion = log[log["champion"]].iloc[0]
    existing.update(
        {
            "environment": {
                "python": sys.version.split()[0],
                "packages": {name: metadata.version(name) for name in ["pandas", "numpy", "scikit-learn", "scipy", "joblib"]},
                "seed": C.SEED,
            },
            "input": {"features_csv": str(C.FEATURES_PATH.relative_to(C.REPO_ROOT)), "sha256": sha256_of(C.FEATURES_PATH)},
            "feature_schema": {
                "categorical": B.GROUP_COLUMNS,
                "numeric": B.FEATURE_COLUMNS,
                "neighborhood_vocabulary": C.NEIGHBORHOODS,
                "category_vocabulary": B.CATEGORY_KEYS,
                "forbidden_predictors": C.FORBIDDEN_PREDICTORS,
            },
            "clipping_policy": "negative predictions clipped to 0; raw predictions are preserved; never clipped to a held-out maximum",
            "approach_a": {
                "approach": APPROACH,
                "selection_metric": C.SELECTION_METRIC,
                "validation_stage_fit": {
                    "split": "train",
                    "first_week": str(train_rows["week_start"].min().date()),
                    "last_week": str(train_rows["week_start"].max().date()),
                    "rows": len(train_rows),
                },
                "validation_stage_score": {
                    "split": "validation",
                    "first_week": str(validation_rows["week_start"].min().date()),
                    "last_week": str(validation_rows["week_start"].max().date()),
                    "rows": len(validation_rows),
                },
                "configurations_tried": len(log),
                "champion": {"run_id": champion["run_id"], "family": champion["family"], "validation_mae": float(champion["mae"])},
                "selected": saved,
            },
        }
    )
    C.MODEL_METADATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    C.MODEL_METADATA_PATH.write_text(json.dumps(existing, indent=2))


# ----------------------------------------------------------------------------
# Reporting
# ----------------------------------------------------------------------------
def baseline_validation_mae() -> dict[str, float]:
    if not C.BASELINE_METRICS_PATH.exists():
        return {}
    table = pd.read_csv(C.BASELINE_METRICS_PATH)
    table = table[table["split"] == "validation"]
    return dict(zip(table["model"], table["mae"]))


def main() -> int:
    try:
        features = load_features()
        print(f"Approach A validation search: {sum(len(expand_grid(g)) for g in GRIDS.values())} configurations")
        log, frames = run_search(features)
    except (FileNotFoundError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    log = select_models(log)
    selected_ids = log.loc[log["selected"], "run_id"]
    predictions = pd.concat([frames[run_id] for run_id in selected_ids], ignore_index=True)

    baselines = baseline_validation_mae()
    overall = score(predictions, RUN_COLUMNS)
    overall.insert(4, "is_baseline", False)
    for name, mae in baselines.items():
        overall[f"mae_improvement_vs_{name}_pct"] = [improvement_pct(mae, value) for value in overall["mae"]]

    write_csv(log, C.APPROACH_A_SEARCH_LOG_PATH)
    write_csv(overall, C.APPROACH_A_VALIDATION_METRICS_PATH)
    write_csv(score(predictions, RUN_COLUMNS + ["category"]), C.APPROACH_A_VALIDATION_BY_CATEGORY_PATH)
    write_csv(score(predictions, RUN_COLUMNS + ["neighborhood"]), C.APPROACH_A_VALIDATION_BY_NEIGHBORHOOD_PATH)
    write_csv(predictions, C.APPROACH_A_VALIDATION_PREDICTIONS_PATH)

    print("\nRefitting selected configurations on train + validation:")
    saved = refit_and_save(features, log)
    write_metadata(features, log, saved)

    champion = log[log["champion"]].iloc[0]
    print("\nSelected configuration per family (validation, requests per neighborhood/category/week):")
    columns = ["model", "run_id", "n_rows", "mae", "rmse", "mean_signed_error"] + [c for c in overall.columns if c.startswith("mae_improvement")]
    print(overall[columns].round(3).to_string(index=False))
    for name, mae in baselines.items():
        print(f"Baseline {name}: validation MAE {mae:.3f}")
    print(f"\nChampion by validation MAE: {champion['family']} ({champion['run_id']}, MAE {champion['mae']:.3f})")
    print(f"Wrote search log, metrics, predictions, models, and {C.MODEL_METADATA_PATH.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())