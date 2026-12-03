# Build the complete weekly panel and the supervised feature table.
#
# Reads   data/processed/requests_clean.csv   (written by src.prepare_data)
# Writes  data/processed/weekly_counts.csv    (complete panel, 756 weeks x 17 x 3)
#         data/processed/features.csv         (supervised rows with split labels)
#
# Run from the repository root:  python -m src.build_features
#
# Conventions
# - A row is labeled by its TARGET week (Monday `week_start`). Every predictor
#   uses only counts from weeks strictly before that Monday.
# - Lags never cross (neighborhood, category) boundaries.
# - month_*: month of the target week's Monday.
# - week_of_year_*: ISO week of the target week's Monday, with ISO week 53 folded
#   into week 52, so the cycle always has period 52.

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from . import constants as C

GROUP_COLUMNS = ["neighborhood", "category"]
LAG_COLUMNS = [f"lag_{k}" for k in C.LAGS]
ROLLING_COLUMNS = [f"rolling_mean_{w}" for w in C.ROLLING_WINDOWS]
CALENDAR_COLUMNS = ["month_sin", "month_cos", "week_of_year_sin", "week_of_year_cos"]
FEATURE_COLUMNS = LAG_COLUMNS + ROLLING_COLUMNS + ["change_1"] + CALENDAR_COLUMNS
CATEGORY_KEYS = list(C.CATEGORIES)
OUTPUT_COLUMNS = ["week_start", "week_end", "neighborhood", "category", "split", "target"] + FEATURE_COLUMNS


def panel_weeks() -> pd.DatetimeIndex:
    # All Monday week starts of the panel.
    weeks = pd.date_range(pd.Timestamp(C.PANEL_START), periods=C.N_WEEKS, freq="7D")
    if weeks[-1] + pd.Timedelta(days=7) != pd.Timestamp(C.PANEL_END_EXCLUSIVE):
        raise ValueError("Panel weeks do not end at PANEL_END_EXCLUSIVE")
    return weeks


def panel_index() -> pd.MultiIndex:
    # Complete Cartesian product, ordered by group then week.
    return pd.MultiIndex.from_product(
        [C.NEIGHBORHOODS, CATEGORY_KEYS, panel_weeks()],
        names=["neighborhood", "category", "week_start"],
    )


def load_requests() -> pd.DataFrame:
    if not C.REQUESTS_CLEAN_PATH.exists():
        raise FileNotFoundError(
            f"{C.REQUESTS_CLEAN_PATH} not found. Run `python -m src.prepare_data` first."
        )
    requests = pd.read_csv(
        C.REQUESTS_CLEAN_PATH,
        usecols=["case_enquiry_id", "week_start", "category", "neighborhood"],
        dtype=str,
        keep_default_na=False,
    )
    requests["week_start"] = pd.to_datetime(requests["week_start"], format="%Y-%m-%d")
    return requests


def build_panel(requests: pd.DataFrame) -> pd.DataFrame:
    # Count requests per (week, neighborhood, category); absent combinations are 0.
    unknown_neighborhoods = set(requests["neighborhood"]) - set(C.NEIGHBORHOODS)
    unknown_categories = set(requests["category"]) - set(CATEGORY_KEYS)
    if unknown_neighborhoods or unknown_categories:
        raise ValueError(
            f"Unknown labels in requests: neighborhoods={sorted(unknown_neighborhoods)}, "
            f"categories={sorted(unknown_categories)}"
        )
    outside = ~requests["week_start"].isin(panel_weeks())
    if outside.any():
        raise ValueError(f"{int(outside.sum())} requests fall outside the panel weeks")

    counts = requests.groupby(["neighborhood", "category", "week_start"]).size()
    panel = counts.reindex(panel_index(), fill_value=0).rename("request_count").reset_index()
    panel["request_count"] = panel["request_count"].astype(int)
    panel["week_end"] = panel["week_start"] + pd.Timedelta(days=6)

    if int(panel["request_count"].sum()) != len(requests):
        raise ValueError("Panel counts do not add up to the number of retained requests")
    return panel[["week_start", "week_end", "neighborhood", "category", "request_count"]]


def assign_split(week_start: pd.Series) -> pd.Series:
    # Chronological split by target-week Monday (see C.SPLITS).
    names = list(C.SPLITS)
    conditions = [
        (week_start >= pd.Timestamp(C.SPLITS[n]["first_monday"]))
        & (week_start <= pd.Timestamp(C.SPLITS[n]["last_monday"]))
        for n in names
    ]
    split = pd.Series(np.select(conditions, names, default=""), index=week_start.index)
    if (split == "").any():
        raise ValueError("Some target weeks do not belong to any split")
    return split


def build_features(panel: pd.DataFrame) -> pd.DataFrame:
    # Supervised rows: predictors from weeks before the target week, target = that week's count.
    df = panel[["week_start", "neighborhood", "category", "request_count"]].copy()
    df = df.sort_values(GROUP_COLUMNS + ["week_start"]).reset_index(drop=True)

    grouped = df.groupby(GROUP_COLUMNS, sort=False)["request_count"]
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

    # Drop the warm-up weeks instead of filling missing lags with zero.
    first_target = pd.Timestamp(C.PANEL_START) + pd.Timedelta(weeks=C.WARMUP_WEEKS)
    df = df[df["week_start"] >= first_target].reset_index(drop=True)
    if df[FEATURE_COLUMNS].isna().any().any():
        raise ValueError("Missing feature values remain after dropping warm-up weeks")

    for column in LAG_COLUMNS + ["change_1"]:
        df[column] = df[column].astype(int)

    df["week_end"] = df["week_start"] + pd.Timedelta(days=6)
    df["split"] = assign_split(df["week_start"])
    return df[OUTPUT_COLUMNS]


def validate_outputs(panel: pd.DataFrame, features: pd.DataFrame) -> None:
    problems = []
    if len(panel) != C.N_PANEL_ROWS:
        problems.append(f"Panel has {len(panel)} rows, expected {C.N_PANEL_ROWS}")
    if panel.duplicated(["week_start", "neighborhood", "category"]).any():
        problems.append("Panel has duplicate (week, neighborhood, category) rows")
    if (panel["request_count"] < 0).any():
        problems.append("Panel has negative counts")
    if len(features) != C.N_SUPERVISED_ROWS:
        problems.append(f"Features have {len(features)} rows, expected {C.N_SUPERVISED_ROWS}")
    if features[GROUP_COLUMNS].drop_duplicates().shape[0] != C.N_GROUPS:
        problems.append(f"Features do not contain exactly {C.N_GROUPS} groups")
    for name, spec in C.SPLITS.items():
        expected = spec["weeks"] * C.N_GROUPS
        observed = int((features["split"] == name).sum())
        if observed != expected:
            problems.append(f"Split {name} has {observed} rows, expected {expected}")
    if problems:
        raise ValueError("Output validation failed:\n  - " + "\n  - ".join(problems))


def write_csv(frame: pd.DataFrame, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


def main() -> int:
    try:
        requests = load_requests()
        panel = build_panel(requests)
        features = build_features(panel)
        validate_outputs(panel, features)
    except (FileNotFoundError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    write_csv(panel, C.WEEKLY_COUNTS_PATH)
    write_csv(features, C.FEATURES_PATH)

    print(f"Panel: {len(panel):,} rows ({C.N_WEEKS} weeks x {len(C.NEIGHBORHOODS)} x {len(C.CATEGORIES)}), "
          f"{int(panel['request_count'].sum()):,} requests, "
          f"{(panel['request_count'] == 0).mean():.1%} zero cells")
    print(f"Features: {len(features):,} rows")
    for name in C.SPLITS:
        part = features[features["split"] == name]
        print(f"  {name:<10} {len(part):>6,} rows  {part['week_start'].min().date()} .. {part['week_start'].max().date()}")
    print(f"Wrote {C.WEEKLY_COUNTS_PATH}\nWrote {C.FEATURES_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())