# Leakage and split-boundary checks.

import numpy as np
import pandas as pd
import pytest

from src import build_features as B
from src import constants as C


@pytest.fixture(scope="module")
def panel():
    rng = np.random.default_rng(0)
    frame = B.panel_index().to_frame(index=False)
    frame["request_count"] = rng.poisson(20, len(frame))
    frame["week_end"] = frame["week_start"] + pd.Timedelta(days=6)
    return frame


@pytest.fixture(scope="module")
def features(panel):
    return B.build_features(panel)


def test_lags_use_only_earlier_weeks_of_the_same_group(panel, features):
    wide = panel.pivot(index="week_start", columns=["neighborhood", "category"], values="request_count")
    first_rows = features.groupby(B.GROUP_COLUMNS).head(1)  # lags nearest the group boundary
    sample = pd.concat([features.sample(500, random_state=1), first_rows])
    for row in sample.itertuples():
        key = (row.neighborhood, row.category)
        assert row.target == wide.at[row.week_start, key]
        for k in C.LAGS:
            earlier = row.week_start - pd.Timedelta(weeks=k)
            assert getattr(row, f"lag_{k}") == wide.at[earlier, key]
        assert row.rolling_mean_2 == pytest.approx((row.lag_1 + row.lag_2) / 2)
        assert row.rolling_mean_4 == pytest.approx((row.lag_1 + row.lag_2 + row.lag_3 + row.lag_4) / 4)
        assert row.change_1 == row.lag_1 - row.lag_2


def test_changing_current_and_future_counts_does_not_change_earlier_features(panel):
    cutoff = pd.Timestamp("2018-06-04")
    altered = panel.copy()
    altered.loc[altered["week_start"] >= cutoff, "request_count"] += 1000

    base = B.build_features(panel)
    changed = B.build_features(altered)

    # A row for week T uses only weeks < T, so rows up to and including the cutoff week are unaffected.
    kept = base["week_start"] <= cutoff
    pd.testing.assert_frame_equal(
        base.loc[kept, B.FEATURE_COLUMNS].reset_index(drop=True),
        changed.loc[kept, B.FEATURE_COLUMNS].reset_index(drop=True),
    )
    # Sanity check: later rows do change, and so does the target at the cutoff.
    later = base["week_start"] > cutoff
    assert not base.loc[later, "lag_1"].equals(changed.loc[later, "lag_1"])
    at_cutoff = base["week_start"] == cutoff
    assert (changed.loc[at_cutoff, "target"].values != base.loc[at_cutoff, "target"].values).all()


def test_warmup_weeks_are_dropped_not_zero_filled(features):
    assert features["week_start"].min() == pd.Timestamp(C.PANEL_START) + pd.Timedelta(weeks=C.WARMUP_WEEKS)
    assert len(features) == C.N_SUPERVISED_ROWS


def test_split_boundaries(features):
    split_of = features.drop_duplicates("week_start").set_index("week_start")["split"]
    assert split_of[pd.Timestamp("2022-12-19")] == "train"
    assert split_of[pd.Timestamp("2022-12-26")] == "validation"  # Sunday is Jan 1, 2023
    assert split_of[pd.Timestamp("2024-12-23")] == "validation"
    assert split_of[pd.Timestamp("2024-12-30")] == "test"        # Sunday is Jan 5, 2025


def test_splits_are_chronological_disjoint_and_whole_weeks(features):
    assert (features.groupby("week_start")["split"].nunique() == 1).all()
    bounds = features.groupby("split")["week_start"].agg(["min", "max"])
    assert bounds.loc["train", "max"] < bounds.loc["validation", "min"]
    assert bounds.loc["validation", "max"] < bounds.loc["test", "min"]


def test_split_year_follows_the_target_weeks_sunday(features):
    years = features.groupby("split")["week_end"].agg(lambda s: set(s.dt.year))
    assert max(years["train"]) == 2022
    assert years["validation"] == {2023, 2024}
    assert years["test"] == {2025}


def test_calendar_features_use_the_target_weeks_monday(features):
    row = features[features["week_start"] == pd.Timestamp("2022-12-26")].iloc[0]
    assert row["month_sin"] == pytest.approx(np.sin(2 * np.pi * 12 / 12))
    assert row["month_cos"] == pytest.approx(np.cos(2 * np.pi * 12 / 12))


def test_iso_week_53_is_folded_into_week_52(features):
    week52 = features[features["week_start"] == pd.Timestamp("2020-12-21")].iloc[0]
    week53 = features[features["week_start"] == pd.Timestamp("2020-12-28")].iloc[0]
    assert week53["week_of_year_sin"] == pytest.approx(week52["week_of_year_sin"])
    assert week53["week_of_year_cos"] == pytest.approx(week52["week_of_year_cos"])