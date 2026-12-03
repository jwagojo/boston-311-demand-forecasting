# Extra out-of-sample check on 2026 records from the legacy (Lagan) 311 system.
#
# Boston moved our request types to a new 311 system in mid-2026. The new system uses different
# service names, finer neighborhood labels, and UTC timestamps, so this check stays on the legacy
# export and stops before the switch. It is a robustness check, not the main result: the main
# held-out result is the 2025 test year (src.evaluate).
#
# Steps
# 1. Read the legacy 2026 zip plus the last days of the 2025 archive (2025-12-29 .. 12-31, which
#    fall after the panel end), and clean them with the same rules as src.prepare_data.
# 2. Cutoff: the first local date a matching service (C.NEW_SYSTEM_SERVICE_NAMES) appears in the
#    new-system zip. Only weeks that end before that date are scored.
# 3. Extend the weekly panel past 2025 and build the same causal features as src.build_features.
# 4. Score the saved Approach A/B models and both baselines on the 2026 weeks. Nothing is refit.
# 5. Volume check: mean weekly requests per month in 2026 vs. the same months in
#    C.VOLUME_REFERENCE_YEARS, to flag drops caused by the migration rather than by demand.
#
# Reads   data/311ServiceRequests-2026.csv.zip, data/311ServiceRequests-2026NewRequest.csv.zip,
#         data/lagan_311_open_data_2025_rvsd3.csv.zip
#         data/processed/weekly_counts.csv, data/processed/features.csv, models/
# Writes  reports/predictions/eval_2026_predictions.csv
#         reports/metrics/eval_2026_metrics.csv, eval_2026_by_category.csv,
#         eval_2026_citywide.csv, eval_2026_volume_check.csv
#
# Run from the repository root:  python -m src.evaluate_2026

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from . import baselines as BL
from . import build_features as B
from . import citywide as W
from . import constants as C
from . import evaluate as E
from . import prepare_data as P
from . import train as T
from .metrics import RUN_COLUMNS, citywide_weekly_totals, score

SPLIT = "2026_legacy"
SCORE_START = pd.Timestamp(C.PANEL_END_EXCLUSIVE)  # first Monday after the panel: 2025-12-29
LEGACY_2026_PATH = C.ARCHIVE_DIR / "311ServiceRequests-2026.csv.zip"
NEW_SYSTEM_PATH = C.ARCHIVE_DIR / "311ServiceRequests-2026NewRequest.csv.zip"


# ----------------------------------------------------------------------------
# Raw inputs
# ----------------------------------------------------------------------------
def read_zip_columns(path, columns: list[str]) -> pd.DataFrame:
    # Read the single CSV inside a zip, ignoring the __MACOSX entry.
    if not path.exists():
        raise FileNotFoundError(f"{P.rel(path)} not found.")
    with P.ZipFile(path) as archive:
        member = P.csv_member_of(archive, path)
        with archive.open(member) as handle:
            header = pd.read_csv(handle, nrows=0, encoding="utf-8-sig").columns.tolist()
        missing = [column for column in columns if column not in header]
        if missing:
            raise ValueError(f"{P.rel(path)} ({member}) is missing required columns: {missing}")
        with archive.open(member) as handle:
            return pd.read_csv(
                handle, usecols=columns, dtype=str, keep_default_na=False, encoding="utf-8-sig"
            )


def read_legacy_2026() -> pd.DataFrame:
    return read_zip_columns(LEGACY_2026_PATH, C.REQUIRED_COLUMNS)


def new_system_cutoff() -> pd.Timestamp:
    # First local calendar date any matching service appears in the new system.
    frame = read_zip_columns(NEW_SYSTEM_PATH, ["service_name", "open_date"])
    names = frame["service_name"].str.strip()
    hits = frame.loc[names.isin(C.NEW_SYSTEM_SERVICE_NAMES.values()), "open_date"]
    if hits.empty:
        raise ValueError(f"No {list(C.NEW_SYSTEM_SERVICE_NAMES.values())} rows in {P.rel(NEW_SYSTEM_PATH)}")
    # New-system timestamps carry a UTC offset ("+00"); convert to Boston wall-clock time.
    local = pd.to_datetime(hits, utc=True, format="ISO8601", errors="coerce").dt.tz_convert(C.TIMEZONE)
    return local.min().tz_localize(None).normalize()


# ----------------------------------------------------------------------------
# Cleaning (same rules as src.prepare_data)
# ----------------------------------------------------------------------------
def clean(frame: pd.DataFrame) -> pd.DataFrame:
    type_clean = frame["type"].str.strip()
    category = type_clean.map(C.LABEL_TO_CATEGORY)
    mask = category.notna()
    selected = frame.loc[mask].copy()
    selected["raw_type"] = type_clean[mask]
    selected["category"] = category[mask]
    print(f"  selected {len(selected):,} rows with the configured labels")

    if (selected["case_enquiry_id"].str.strip() == "").any():
        raise ValueError("Selected rows have a blank case_enquiry_id")
    before = len(selected)
    selected = selected.drop_duplicates(P.DUP_FIELDS, keep="first")
    conflicts = selected["case_enquiry_id"].duplicated(keep=False)
    if conflicts.any():
        raise ValueError(f"{int(selected.loc[conflicts, 'case_enquiry_id'].nunique())} case IDs have conflicting records")
    print(f"  removed {before - len(selected):,} exact duplicate rows")

    raw_ts = selected["open_dt"].str.strip()
    if raw_ts.str.contains(P.OFFSET_PATTERN, regex=True).any():
        raise ValueError("Legacy open_dt values carry a UTC offset; the naive-local policy does not apply")
    ts = pd.to_datetime(raw_ts, format="ISO8601", errors="coerce")
    print(f"  removed {int(ts.isna().sum()):,} rows with a missing or unparseable open_dt")
    selected = selected.loc[ts.notna()].copy()
    selected["open_ts"] = ts[ts.notna()]

    trimmed = selected["neighborhood"].str.strip()
    excluded = trimmed.isin(C.NEIGHBORHOOD_EXCLUSIONS.values())
    print(f"  removed {int(excluded.sum()):,} rows with an excluded neighborhood (blank, Boston, Chestnut Hill)")
    selected = selected.loc[~excluded].copy()
    selected["neighborhood"] = trimmed[~excluded].map(lambda value: C.NEIGHBORHOOD_ALIASES.get(value, value))
    unexpected = sorted(set(selected["neighborhood"]) - set(C.NEIGHBORHOODS))
    if unexpected:
        raise ValueError(f"Unexpected neighborhood labels after aliasing: {unexpected}")

    open_date = selected["open_ts"].dt.normalize()
    selected["week_start"] = open_date - pd.to_timedelta(selected["open_ts"].dt.day_of_week, unit="D")
    return selected


# ----------------------------------------------------------------------------
# Panel and features
# ----------------------------------------------------------------------------
def extend_panel(panel: pd.DataFrame, requests: pd.DataFrame, last_monday: pd.Timestamp) -> pd.DataFrame:
    # Append the post-2025 weeks to the existing panel; absent combinations are 0.
    weeks = pd.date_range(SCORE_START, last_monday, freq="7D")
    index = pd.MultiIndex.from_product(
        [C.NEIGHBORHOODS, B.CATEGORY_KEYS, weeks], names=["neighborhood", "category", "week_start"]
    )
    in_window = requests[requests["week_start"].isin(weeks)]
    counts = in_window.groupby(["neighborhood", "category", "week_start"]).size()
    new = counts.reindex(index, fill_value=0).rename("request_count").reset_index()
    new["week_end"] = new["week_start"] + pd.Timedelta(days=6)
    columns = ["week_start", "week_end", "neighborhood", "category", "request_count"]
    return pd.concat([panel[columns], new[columns]], ignore_index=True)


def causal_features(panel: pd.DataFrame) -> pd.DataFrame:
    # The predictors of src.build_features, without its fixed split labels (2026 lies outside them).
    df = panel[["week_start", "neighborhood", "category", "request_count"]].copy()
    df = df.sort_values(B.GROUP_COLUMNS + ["week_start"]).reset_index(drop=True)
    grouped = df.groupby(B.GROUP_COLUMNS, sort=False)["request_count"]
    for k in C.LAGS:
        df[f"lag_{k}"] = grouped.shift(k)
    for w in C.ROLLING_WINDOWS:
        df[f"rolling_mean_{w}"] = df[[f"lag_{k}" for k in range(1, w + 1)]].mean(axis=1, skipna=False)
    df["change_1"] = df["lag_1"] - df["lag_2"]
    month = df["week_start"].dt.month
    iso_week = df["week_start"].dt.isocalendar().week.astype(int).clip(upper=52)
    df["month_sin"] = np.sin(2 * np.pi * month / 12)
    df["month_cos"] = np.cos(2 * np.pi * month / 12)
    df["week_of_year_sin"] = np.sin(2 * np.pi * iso_week / 52)
    df["week_of_year_cos"] = np.cos(2 * np.pi * iso_week / 52)
    df = df.rename(columns={"request_count": "target"})
    df["week_end"] = df["week_start"] + pd.Timedelta(days=6)
    return df


def check_matches_build_features(features: pd.DataFrame) -> None:
    # Guard against drift from src.build_features: the 2025 test rows must be identical.
    reference = BL.load_features()
    reference = reference[reference["split"] == "test"]
    key = ["week_start", "neighborhood", "category"]
    merged = reference.merge(features, on=key, suffixes=("_ref", ""), validate="one_to_one")
    columns = ["target"] + B.FEATURE_COLUMNS
    if len(merged) != len(reference) or not np.allclose(merged[[f"{c}_ref" for c in columns]], merged[columns]):
        raise ValueError("Recomputed features differ from data/processed/features.csv; check src.build_features")


# ----------------------------------------------------------------------------
# Predictions (no fitting)
# ----------------------------------------------------------------------------
def baseline_predictions(rows: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for model, column in BL.BASELINES.items():
        raw = rows[column].astype(float).to_numpy()
        frame = T.prediction_frame(rows, f"baseline_{model}", model, raw, approach="baseline")
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def model_predictions(rows: pd.DataFrame, city_rows: pd.DataFrame, metadata: dict) -> pd.DataFrame:
    frames = []
    for family, info in metadata["approach_a"]["selected"].items():
        pipeline = E.load_model(C.approach_a_model_path(family))
        raw = pipeline.predict(rows[T.MODEL_INPUT_COLUMNS])
        frames.append(T.prediction_frame(rows, info["run_id"], family, raw))
    for family, info in metadata["approach_b"]["selected"].items():
        bundle = E.load_model(C.approach_b_model_path(family))
        raw = bundle["pipeline"].predict(city_rows[bundle["input_columns"]])
        frames.append(W.allocate(rows, city_rows, raw, bundle["shares"], info["run_id"], family))
    return pd.concat(frames, ignore_index=True)


# ----------------------------------------------------------------------------
# Volume check
# ----------------------------------------------------------------------------
def volume_check(panel: pd.DataFrame) -> pd.DataFrame:
    # Mean weekly citywide requests per category and month: 2026 vs. the reference years.
    city = panel.groupby(["week_start", "category"], as_index=False)["request_count"].sum()
    city["year"] = city["week_start"].dt.year
    city["month"] = city["week_start"].dt.month
    weekly = city.groupby(["category", "year", "month"])["request_count"].mean().rename("mean_weekly")
    weekly = weekly.reset_index()
    current = weekly[weekly["year"] == 2026].set_index(["category", "month"])["mean_weekly"]
    reference = weekly[weekly["year"].isin(C.VOLUME_REFERENCE_YEARS)].groupby(["category", "month"])["mean_weekly"]
    table = pd.DataFrame(
        {
            "mean_weekly_2026": current,
            "reference_mean": reference.mean(),
            "reference_min": reference.min(),
            "reference_max": reference.max(),
        }
    ).dropna(subset=["mean_weekly_2026"])
    table["ratio_to_reference"] = table["mean_weekly_2026"] / table["reference_mean"]
    table["below_reference_min"] = table["mean_weekly_2026"] < table["reference_min"]
    return table.reset_index()


# ----------------------------------------------------------------------------
def main() -> int:
    try:
        metadata = E.load_metadata()
        cutoff = new_system_cutoff()
        # Last Monday whose week (Monday-Sunday) ends before the cutoff date.
        last_monday = cutoff - pd.Timedelta(days=7) - pd.Timedelta(days=cutoff.day_of_week)
        if last_monday < SCORE_START:
            raise ValueError(f"The cutoff {cutoff.date()} leaves no complete 2026 weeks to score")
        print(f"New system first shows a matching service on {cutoff.date()}; scoring weeks "
              f"{SCORE_START.date()} .. {last_monday.date()}")

        print(f"Reading {P.rel(C.SOURCE_FILES[2025])} (late-December days) and {P.rel(LEGACY_2026_PATH)} ...")
        _, frame_2025, _ = P.read_annual_file(2025, C.SOURCE_FILES[2025])
        raw = pd.concat([frame_2025, read_legacy_2026()], ignore_index=True)
        requests = clean(raw)
        requests = requests[(requests["open_ts"] >= SCORE_START) & (requests["week_start"] <= last_monday)]
        print(f"  {len(requests):,} cleaned requests in the scored weeks")

        panel = extend_panel(W.load_panel(), requests, last_monday)
        features = causal_features(panel)
        check_matches_build_features(features)
        city_features = causal_features(W.citywide_panel(panel))
    except (FileNotFoundError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    in_window = lambda frame: frame[(frame["week_start"] >= SCORE_START) & (frame["week_start"] <= last_monday)]
    rows = in_window(features).assign(split=SPLIT).reset_index(drop=True)
    city_rows = in_window(city_features).reset_index(drop=True)
    predictions = pd.concat([baseline_predictions(rows), model_predictions(rows, city_rows, metadata)], ignore_index=True)

    overall = E.overall_metrics(predictions)
    by_category = score(predictions, RUN_COLUMNS + ["category"])
    citywide = score(citywide_weekly_totals(predictions), RUN_COLUMNS + ["category"])
    volume = volume_check(panel)

    BL.write_csv(predictions, C.EVAL_2026_PREDICTIONS_PATH)
    BL.write_csv(overall, C.EVAL_2026_METRICS_PATH)
    BL.write_csv(by_category, C.EVAL_2026_BY_CATEGORY_PATH)
    BL.write_csv(citywide, C.EVAL_2026_CITYWIDE_PATH)
    BL.write_csv(volume, C.EVAL_2026_VOLUME_CHECK_PATH)

    print("\nVolume check: mean weekly citywide requests, 2026 vs. "
          f"{min(C.VOLUME_REFERENCE_YEARS)}-{max(C.VOLUME_REFERENCE_YEARS)} (same month):")
    print(volume.round(2).to_string(index=False))
    print(f"\n2026 legacy weeks ({rows['week_start'].nunique()} weeks, requests per neighborhood/category/week):")
    columns = ["run_id", "approach", "n_rows", "mae", "rmse", "mean_signed_error"]
    columns += [c for c in overall.columns if c.startswith("mae_improvement")]
    print(overall[columns].round(3).to_string(index=False))
    print("\nBy category (MAE / mean signed error; positive error = overprediction):")
    print(by_category.pivot_table(index="run_id", columns="category", values=["mae", "mean_signed_error"]).round(2).to_string())
    print(f"\nWrote {len(predictions):,} prediction rows and 4 tables under reports/")
    return 0


if __name__ == "__main__":
    sys.exit(main())