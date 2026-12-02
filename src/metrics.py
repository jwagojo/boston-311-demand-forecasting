# Shared scoring used by baselines, models, and the citywide-allocation comparison.
#
# Conventions (spec Section 11)
# - error = prediction - actual, so a negative mean signed error means underprediction.
# - MAE is the primary metric, RMSE the secondary one. No MAPE: weekly targets can be zero.
# - Units are requests per neighborhood/category/week unless the rows are citywide totals.

from __future__ import annotations

import numpy as np
import pandas as pd

RUN_COLUMNS = ["run_id", "split", "approach", "model"]


def score(predictions: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    # MAE, RMSE, signed bias, and underprediction share for each group in `by`.
    #
    # Needs the columns `actual_count` and `prediction` plus those named in `by`.
    work = predictions.assign(error=predictions["prediction"] - predictions["actual_count"])
    work["abs_error"] = work["error"].abs()
    work["sq_error"] = work["error"] ** 2
    work["underpredicted"] = (work["error"] < 0).astype(float)

    out = work.groupby(by, sort=False).agg(
        n_rows=("error", "size"),
        mae=("abs_error", "mean"),
        mse=("sq_error", "mean"),
        mean_signed_error=("error", "mean"),
        fraction_underpredicted=("underpredicted", "mean"),
    )
    out["rmse"] = np.sqrt(out["mse"])
    out = out.drop(columns="mse").reset_index()
    return out[by + ["n_rows", "mae", "rmse", "mean_signed_error", "fraction_underpredicted"]]


def improvement_pct(baseline_mae: float, model_mae: float) -> float:
    # 100 * (MAE_baseline - MAE_model) / MAE_baseline; undefined (NaN) if the baseline MAE is zero.
    if baseline_mae == 0 or pd.isna(baseline_mae):
        return float("nan")
    return 100.0 * (baseline_mae - model_mae) / baseline_mae


def citywide_weekly_totals(predictions: pd.DataFrame) -> pd.DataFrame:
    # Sum neighborhood rows to one citywide total per run, category, and week.
    #
    # The result has the same `actual_count` / `prediction` columns, so `score` works on it.
    # Its units are requests per category per week for the whole city.
    keys = RUN_COLUMNS + ["week_start", "week_end", "category"]
    return (
        predictions.groupby(keys, sort=False)[["actual_count", "prediction_raw", "prediction"]]
        .sum()
        .reset_index()
    )