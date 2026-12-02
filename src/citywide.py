# Approach B: forecast each category's citywide weekly total, then allocate it to neighborhoods
# with fixed shares fitted on the fit period only.
#
# Steps
# 1. Sum the weekly panel over the 17 neighborhoods: one citywide series per category.
# 2. Build the same causal features as Approach A (lags, rolling means, calendar) on that series.
# 3. Fit every configuration in each family's grid on TRAIN; allocate with TRAIN shares;
#    score on VALIDATION at neighborhood/category/week resolution (the same unit as Approach A).
# 4. Select the lowest-validation-MAE configuration per family and the champion.
# 5. Refit the selected configurations on TRAIN + VALIDATION with TRAIN + VALIDATION shares and
#    save each pipeline together with its shares.
#
# Shares: share[n, c] = sum over fit weeks of y[n, c] / sum over fit weeks of citywide y[c], using every
# panel week up to the fit period's last week (warm-up weeks included). They are frozen for the whole
# validation or test run and never use held-out outcomes.
#
# The test split is never read for fitting or selection.
#
# Reads   data/processed/features.csv, data/processed/weekly_counts.csv
# Writes  reports/metrics/approach_b_validation_*.csv, reports/predictions/approach_b_validation_predictions.csv,
#         reports/metrics/approach_comparison_validation.csv, models/approach_b_<family>.joblib,
#         models/model_metadata.json (merged; section "approach_b")
#
# Run from the repository root:  python -m src.citywide

from __future__ import annotations

import json
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from . import build_features as B
from . import constants as C
from . import train as T
from .baselines import load_features, write_csv
from .metrics import RUN_COLUMNS, citywide_weekly_totals, improvement_pct, score

APPROACH = "B_citywide_allocation"
CITYWIDE_LABEL = "Citywide"
CITYWIDE_INPUT_COLUMNS = ["category"] + B.FEATURE_COLUMNS


# ----------------------------------------------------------------------------
# Citywide series, shares, and allocation
# ----------------------------------------------------------------------------
def load_panel() -> pd.DataFrame:
    if not C.WEEKLY_COUNTS_PATH.exists():
        raise FileNotFoundError(f"{C.WEEKLY_COUNTS_PATH} not found. Run `python -m src.build_features` first.")
    panel = pd.read_csv(C.WEEKLY_COUNTS_PATH, parse_dates=["week_start", "week_end"])
    if len(panel) != C.N_PANEL_ROWS:
        raise ValueError(f"Panel has {len(panel)} rows, expected {C.N_PANEL_ROWS}")
    return panel


def citywide_panel(panel: pd.DataFrame) -> pd.DataFrame:
    # One row per (week, category): the sum over the 17 retained neighborhoods.
    city = panel.groupby(["week_start", "category"], as_index=False)["request_count"].sum()
    city["neighborhood"] = CITYWIDE_LABEL  # lets the shared feature builder treat it as one group per category
    return city


def fit_shares(panel: pd.DataFrame, last_fit_monday) -> pd.DataFrame:
    # Neighborhood shares of each category's citywide total, from panel weeks up to `last_fit_monday`.
    fit = panel[panel["week_start"] <= pd.Timestamp(last_fit_monday)]
    totals = fit.groupby("category")["request_count"].sum().reindex(B.CATEGORY_KEYS)
    if totals.isna().any() or (totals == 0).any():
        raise ValueError(
            "Unsupported comparison: a category has a zero (or missing) citywide total in the fit period: "
            f"{totals.to_dict()}"
        )
    counts = fit.groupby(["neighborhood", "category"], as_index=False)["request_count"].sum()
    counts["share"] = counts["request_count"] / counts["category"].map(totals)
    shares = counts[["neighborhood", "category", "share"]].reset_index(drop=True)
    if not np.allclose(shares.groupby("category")["share"].sum(), 1.0):
        raise ValueError("Shares do not sum to 1 within each category")
    return shares


def allocate(rows: pd.DataFrame, city_rows: pd.DataFrame, city_raw, shares: pd.DataFrame,
             run_id: str, family: str) -> pd.DataFrame:
    # prediction[n, c, t] = share[n, c] * citywide_prediction[c, t]; negatives are clipped to 0.
    city = pd.DataFrame(
        {
            "week_start": city_rows["week_start"].to_numpy(),
            "category": city_rows["category"].to_numpy(),
            "city_raw": np.asarray(city_raw, dtype=float),
        }
    )
    merged = (
        rows.reset_index(drop=True)
        .merge(shares, on=["neighborhood", "category"], how="left", validate="many_to_one")
        .merge(city, on=["week_start", "category"], how="left", validate="many_to_one")
    )
    if merged[["share", "city_raw"]].isna().any().any():
        raise ValueError("Some rows have no share or no citywide forecast")
    raw = (merged["share"] * merged["city_raw"]).to_numpy()
    return T.prediction_frame(merged, run_id, family, raw, approach=APPROACH)


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------
def make_pipeline(family: str, params: dict) -> Pipeline:
    # Category (one-hot) plus the numeric features; no neighborhood information.
    encoder = OneHotEncoder(
        categories=[B.CATEGORY_KEYS],
        drop="first" if family == "linear_regression" else None,
        handle_unknown="error",
        sparse_output=False,
    )
    preprocessing = ColumnTransformer(
        [("categorical", encoder, ["category"]), ("numeric", "passthrough", B.FEATURE_COLUMNS)],
        remainder="drop",
    )
    return Pipeline([("preprocess", preprocessing), ("model", T.make_estimator(family, params))])


def run_search(city_features: pd.DataFrame, neighborhood_rows: pd.DataFrame,
               shares: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    fit_rows = city_features[city_features["split"] == "train"]
    validation_city = city_features[city_features["split"] == "validation"]
    validation_rows = neighborhood_rows[neighborhood_rows["split"] == "validation"]
    if fit_rows.empty or validation_city.empty or validation_rows.empty:
        raise ValueError("Train or validation rows are missing")

    log_rows, frames = [], {}
    for family, grid in T.GRIDS.items():
        for number, params in enumerate(T.expand_grid(grid), start=1):
            run_id = f"B_{family}_{number:02d}"
            started = time.perf_counter()
            pipeline = make_pipeline(family, params).fit(fit_rows[CITYWIDE_INPUT_COLUMNS], fit_rows["target"])
            seconds = time.perf_counter() - started

            city_raw = pipeline.predict(validation_city[CITYWIDE_INPUT_COLUMNS])
            frame = allocate(validation_rows, validation_city, city_raw, shares, run_id, family)
            result = score(frame, RUN_COLUMNS).iloc[0]
            city_result = score(citywide_weekly_totals(frame), RUN_COLUMNS).iloc[0]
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
                    "citywide_weekly_mae": float(city_result["mae"]),
                    "share_fit_last_week": str(pd.Timestamp(C.SPLITS["train"]["last_monday"]).date()),
                    "fit_seconds": round(seconds, 2),
                }
            )
            frames[run_id] = frame
            print(f"  {run_id:<26} {json.dumps(params):<62} MAE {result['mae']:.3f}  ({seconds:.1f}s)")
    return pd.DataFrame(log_rows), frames


# ----------------------------------------------------------------------------
# Final refit
# ----------------------------------------------------------------------------
def final_city_rows(city_features: pd.DataFrame) -> pd.DataFrame:
    rows = city_features[city_features["split"].isin(["train", "validation"])]
    if (rows["split"] == "test").any():
        raise ValueError("Test rows leaked into the final fit")
    return rows


def refit_and_save(city_features: pd.DataFrame, panel: pd.DataFrame, log: pd.DataFrame) -> dict:
    rows = final_city_rows(city_features)
    last_fit_monday = C.SPLITS["validation"]["last_monday"]
    shares = fit_shares(panel, last_fit_monday)
    share_first_week = str(panel["week_start"].min().date())
    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    saved = {}
    for chosen in log[log["selected"]].itertuples():
        params = json.loads(chosen.params)
        pipeline = make_pipeline(chosen.family, params).fit(rows[CITYWIDE_INPUT_COLUMNS], rows["target"])
        path = C.approach_b_model_path(chosen.family)
        joblib.dump(
            {
                "approach": APPROACH,
                "family": chosen.family,
                "pipeline": pipeline,
                "shares": shares,
                "share_fit_first_week": share_first_week,
                "share_fit_last_week": str(pd.Timestamp(last_fit_monday).date()),
                "input_columns": CITYWIDE_INPUT_COLUMNS,
            },
            path,
        )
        saved[chosen.family] = {
            "run_id": chosen.run_id,
            "params": params,
            "validation_mae": chosen.mae,
            "validation_rmse": chosen.rmse,
            "model_file": str(path.relative_to(C.REPO_ROOT)),
            "refit_rows": len(rows),
            "refit_first_week": str(rows["week_start"].min().date()),
            "refit_last_week": str(rows["week_start"].max().date()),
            "share_fit_first_week": share_first_week,
            "share_fit_last_week": str(pd.Timestamp(last_fit_monday).date()),
            "champion": bool(chosen.champion),
        }
        print(f"  saved {path.name}  (refit on {len(rows):,} citywide rows; shares through {last_fit_monday})")
    return saved


def write_metadata(log: pd.DataFrame, saved: dict) -> None:
    # Merge Approach B's section into models/model_metadata.json, keeping any other sections.
    existing = json.loads(C.MODEL_METADATA_PATH.read_text()) if C.MODEL_METADATA_PATH.exists() else {}
    champion = log[log["champion"]].iloc[0]
    existing["approach_b"] = {
        "approach": APPROACH,
        "selection_metric": C.SELECTION_METRIC,
        "selection_resolution": "neighborhood/category/week, after allocation",
        "citywide_input_columns": CITYWIDE_INPUT_COLUMNS,
        "inputs": {
            "features_csv_sha256": T.sha256_of(C.FEATURES_PATH),
            "weekly_counts_csv_sha256": T.sha256_of(C.WEEKLY_COUNTS_PATH),
        },
        "validation_stage": {
            "share_fit_first_week": str(pd.Timestamp(C.PANEL_START).date()),
            "share_fit_last_week": str(pd.Timestamp(C.SPLITS["train"]["last_monday"]).date()),
        },
        "configurations_tried": len(log),
        "champion": {"run_id": champion["run_id"], "family": champion["family"], "validation_mae": float(champion["mae"])},
        "selected": saved,
    }
    C.MODEL_METADATA_PATH.write_text(json.dumps(existing, indent=2))


# ----------------------------------------------------------------------------
# Comparison with Approach A
# ----------------------------------------------------------------------------
def _normalize(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    for column in ["week_start", "week_end"]:
        frame[column] = pd.to_datetime(frame[column]).astype("datetime64[ns]")
    return frame


def paired_week_bootstrap(a: pd.DataFrame, b: pd.DataFrame, reps: int = 2000) -> tuple[float, float, float]:
    # MAE(A) - MAE(B) with a 95% interval from resampling whole weeks. Positive means B is better.
    key = ["week_start", "neighborhood", "category"]
    merged = a.merge(b, on=key, suffixes=("_a", "_b"), validate="one_to_one")
    merged["err_a"] = (merged["prediction_a"] - merged["actual_count_a"]).abs()
    merged["err_b"] = (merged["prediction_b"] - merged["actual_count_a"]).abs()
    weekly = merged.groupby("week_start")[["err_a", "err_b"]].sum()
    rows_per_week = len(merged) / len(weekly)
    rng = np.random.default_rng(C.SEED)
    gains = []
    for _ in range(reps):
        sample = weekly.iloc[rng.integers(0, len(weekly), len(weekly))].sum()
        gains.append((sample["err_a"] - sample["err_b"]) / (rows_per_week * len(weekly)))
    low, high = np.percentile(gains, [2.5, 97.5])
    return float(np.mean(gains)), float(low), float(high)


def compare_with_approach_a(b_predictions: pd.DataFrame, b_log: pd.DataFrame) -> pd.DataFrame | None:
    if not (C.APPROACH_A_VALIDATION_PREDICTIONS_PATH.exists() and C.APPROACH_A_SEARCH_LOG_PATH.exists()):
        print("Approach A outputs not found; run `python -m src.train` to enable the comparison.")
        return None
    a_predictions = _normalize(pd.read_csv(C.APPROACH_A_VALIDATION_PREDICTIONS_PATH))
    b_predictions = _normalize(b_predictions)
    a_log = pd.read_csv(C.APPROACH_A_SEARCH_LOG_PATH)

    def one_row(label, a_frame, b_frame):
        mae_a = float(score(a_frame, ["approach"])["mae"].iloc[0])
        mae_b = float(score(b_frame, ["approach"])["mae"].iloc[0])
        city_a = float(score(citywide_weekly_totals(a_frame), ["approach"])["mae"].iloc[0])
        city_b = float(score(citywide_weekly_totals(b_frame), ["approach"])["mae"].iloc[0])
        gain, low, high = paired_week_bootstrap(a_frame, b_frame)
        return {
            "comparison": label,
            "mae_A_neighborhood": mae_a,
            "mae_B_citywide_allocation": mae_b,
            "B_vs_A_improvement_pct": improvement_pct(mae_a, mae_b),  # positive: B better
            "mae_gain_B_over_A": gain,
            "ci_low": low,
            "ci_high": high,
            "citywide_weekly_mae_A": city_a,
            "citywide_weekly_mae_B": city_b,
        }

    rows = [
        one_row(family, a_predictions[a_predictions["model"] == family], b_predictions[b_predictions["model"] == family])
        for family in C.MODEL_FAMILIES
    ]
    a_champion = a_log.loc[a_log["champion"], "run_id"].iloc[0]
    b_champion = b_log.loc[b_log["champion"], "run_id"].iloc[0]
    rows.append(
        one_row(
            f"champions (A {a_champion} vs B {b_champion})",
            a_predictions[a_predictions["run_id"] == a_champion],
            b_predictions[b_predictions["run_id"] == b_champion],
        )
    )
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
def main() -> int:
    try:
        features = load_features()
        panel = load_panel()
        city_features = B.build_features(citywide_panel(panel))
        shares = fit_shares(panel, C.SPLITS["train"]["last_monday"])
        print(f"Approach B validation search: {sum(len(T.expand_grid(g)) for g in T.GRIDS.values())} configurations "
              f"(shares from {panel['week_start'].min().date()} through {C.SPLITS['train']['last_monday']})")
        log, frames = run_search(city_features, features, shares)
    except (FileNotFoundError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    log = T.select_models(log)
    predictions = pd.concat([frames[run_id] for run_id in log.loc[log["selected"], "run_id"]], ignore_index=True)

    baselines = T.baseline_validation_mae()
    overall = score(predictions, RUN_COLUMNS)
    overall.insert(4, "is_baseline", False)
    for name, mae in baselines.items():
        overall[f"mae_improvement_vs_{name}_pct"] = [improvement_pct(mae, value) for value in overall["mae"]]

    write_csv(log, C.APPROACH_B_SEARCH_LOG_PATH)
    write_csv(overall, C.APPROACH_B_VALIDATION_METRICS_PATH)
    write_csv(score(predictions, RUN_COLUMNS + ["category"]), C.APPROACH_B_VALIDATION_BY_CATEGORY_PATH)
    write_csv(score(predictions, RUN_COLUMNS + ["neighborhood"]), C.APPROACH_B_VALIDATION_BY_NEIGHBORHOOD_PATH)
    write_csv(predictions, C.APPROACH_B_VALIDATION_PREDICTIONS_PATH)

    print("\nRefitting selected configurations on train + validation:")
    saved = refit_and_save(city_features, panel, log)
    write_metadata(log, saved)

    champion = log[log["champion"]].iloc[0]
    print("\nSelected configuration per family (validation, requests per neighborhood/category/week):")
    columns = ["model", "run_id", "n_rows", "mae", "rmse", "mean_signed_error"] + [c for c in overall.columns if c.startswith("mae_improvement")]
    print(overall[columns].round(3).to_string(index=False))
    print(f"Champion by validation MAE: {champion['family']} ({champion['run_id']}, MAE {champion['mae']:.3f})")

    comparison = compare_with_approach_a(predictions, log)
    if comparison is not None:
        write_csv(comparison, C.APPROACH_COMPARISON_PATH)
        print("\nApproach A (neighborhood history) vs Approach B (citywide forecast x fixed shares), validation:")
        print("B_vs_A_improvement_pct and mae_gain_B_over_A are positive when B is better.")
        print(comparison.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())