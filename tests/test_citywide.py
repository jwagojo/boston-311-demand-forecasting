# Approach B contracts: citywide series, fit-only shares, and allocation.

import numpy as np
import pandas as pd
import pytest

from src import build_features as B
from src import citywide as CW
from src import constants as C


@pytest.fixture(scope="module")
def panel():
    rng = np.random.default_rng(0)
    frame = B.panel_index().to_frame(index=False)
    means = {name: 5 + 2 * i for i, name in enumerate(C.NEIGHBORHOODS)}
    frame["request_count"] = rng.poisson(frame["neighborhood"].map(means).to_numpy())
    frame["week_end"] = frame["week_start"] + pd.Timedelta(days=6)
    return frame


@pytest.fixture(scope="module")
def city_features(panel):
    return B.build_features(CW.citywide_panel(panel))


@pytest.fixture(scope="module")
def neighborhood_features(panel):
    return B.build_features(panel)


def test_citywide_panel_sums_the_neighborhoods(panel):
    city = CW.citywide_panel(panel)
    assert len(city) == C.N_WEEKS * 3
    assert city["request_count"].sum() == panel["request_count"].sum()
    week, category = pd.Timestamp("2015-03-02"), "street_cleaning"
    expected = panel[(panel["week_start"] == week) & (panel["category"] == category)]["request_count"].sum()
    actual = city[(city["week_start"] == week) & (city["category"] == category)]["request_count"].iloc[0]
    assert actual == expected


def test_citywide_features_have_three_rows_per_week_and_no_neighborhood(city_features):
    assert len(city_features) == (C.N_WEEKS - C.WARMUP_WEEKS) * 3
    assert city_features["split"].value_counts().to_dict() == {"train": 595 * 3, "validation": 105 * 3, "test": 52 * 3}
    assert "neighborhood" not in CW.CITYWIDE_INPUT_COLUMNS
    assert "target" not in CW.CITYWIDE_INPUT_COLUMNS


def test_citywide_lags_use_earlier_citywide_weeks(panel, city_features):
    city = CW.citywide_panel(panel).pivot(index="week_start", columns="category", values="request_count")
    for row in city_features.sample(100, random_state=1).itertuples():
        for k in C.LAGS:
            assert getattr(row, f"lag_{k}") == city.at[row.week_start - pd.Timedelta(weeks=k), row.category]


def test_shares_sum_to_one_per_category(panel):
    shares = CW.fit_shares(panel, "2018-06-04")
    assert len(shares) == 17 * 3
    assert np.allclose(shares.groupby("category")["share"].sum(), 1.0)
    assert (shares["share"] > 0).all()


def test_shares_use_only_the_fit_period_and_include_warmup_weeks(panel):
    cutoff = pd.Timestamp("2018-06-04")
    base = CW.fit_shares(panel, cutoff)

    later = panel.copy()
    later.loc[later["week_start"] > cutoff, "request_count"] += 1000  # held-out outcomes must not matter
    pd.testing.assert_frame_equal(base, CW.fit_shares(later, cutoff))

    earlier = panel.copy()
    earlier.loc[earlier["week_start"] <= cutoff, "request_count"] += 7  # fit-period outcomes must matter
    assert not np.allclose(base["share"], CW.fit_shares(earlier, cutoff)["share"])

    fit = panel[panel["week_start"] <= cutoff]  # includes 2011-07-04 .. 2011-07-25
    cell = fit[(fit["neighborhood"] == "Back Bay") & (fit["category"] == "pothole_repair")]["request_count"].sum()
    total = fit[fit["category"] == "pothole_repair"]["request_count"].sum()
    row = base[(base["neighborhood"] == "Back Bay") & (base["category"] == "pothole_repair")]
    assert row["share"].iloc[0] == pytest.approx(cell / total)


def test_zero_category_total_stops_the_comparison(panel):
    broken = panel.copy()
    broken.loc[broken["category"] == "pothole_repair", "request_count"] = 0
    with pytest.raises(ValueError, match="Unsupported comparison"):
        CW.fit_shares(broken, "2018-06-04")


def test_allocation_hand_example():
    rows = pd.DataFrame(
        {
            "split": "validation",
            "week_start": pd.to_datetime(["2023-01-02", "2023-01-02"]),
            "week_end": pd.to_datetime(["2023-01-08", "2023-01-08"]),
            "neighborhood": ["Back Bay", "Roxbury"],
            "category": "pothole_repair",
            "target": [3, 5],
        }
    )
    city_rows = rows.head(1).assign(neighborhood=CW.CITYWIDE_LABEL)
    shares = pd.DataFrame(
        {"neighborhood": ["Back Bay", "Roxbury"], "category": "pothole_repair", "share": [0.25, 0.75]}
    )
    frame = CW.allocate(rows, city_rows, [8.0], shares, "B_test_01", "linear_regression")
    assert frame["prediction"].tolist() == [2.0, 6.0]
    assert set(frame["approach"]) == {CW.APPROACH}


def test_allocation_conserves_the_clipped_citywide_forecast(panel, city_features, neighborhood_features):
    shares = CW.fit_shares(panel, C.SPLITS["train"]["last_monday"])
    validation_city = city_features[city_features["split"] == "validation"]
    validation_rows = neighborhood_features[neighborhood_features["split"] == "validation"]
    city_raw = np.random.default_rng(1).normal(250, 120, len(validation_city))
    city_raw[0] = -40.0  # exercise clipping

    frame = CW.allocate(validation_rows, validation_city, city_raw, shares, "B_test_01", "random_forest")
    assert len(frame) == len(validation_rows)
    assert (frame["prediction"] >= 0).all()
    assert (frame["prediction_raw"] < 0).any()  # raw values are preserved

    allocated = frame.groupby(["week_start", "category"])["prediction"].sum()
    expected = pd.Series(
        np.clip(city_raw, 0, None),
        index=pd.MultiIndex.from_arrays(
            [validation_city["week_start"], validation_city["category"]], names=["week_start", "category"]
        ),
    )
    np.testing.assert_allclose(allocated.reindex(expected.index).to_numpy(), expected.to_numpy())


def test_allocation_rejects_a_missing_share(panel, city_features, neighborhood_features):
    shares = CW.fit_shares(panel, C.SPLITS["train"]["last_monday"])
    shares = shares[shares["neighborhood"] != "Back Bay"]
    validation_city = city_features[city_features["split"] == "validation"]
    validation_rows = neighborhood_features[neighborhood_features["split"] == "validation"]
    with pytest.raises(ValueError):
        CW.allocate(validation_rows, validation_city, np.ones(len(validation_city)), shares, "B_test_01", "random_forest")


def test_pipeline_encoding_and_unknown_category(city_features):
    rows = city_features[city_features["split"] == "train"]
    n_numeric = len(B.FEATURE_COLUMNS)
    linear = CW.make_pipeline("linear_regression", {}).fit(rows[CW.CITYWIDE_INPUT_COLUMNS], rows["target"])
    forest = CW.make_pipeline("random_forest", {"n_estimators": 5}).fit(rows[CW.CITYWIDE_INPUT_COLUMNS], rows["target"])
    assert len(linear.named_steps["preprocess"].get_feature_names_out()) == (3 - 1) + n_numeric
    assert len(forest.named_steps["preprocess"].get_feature_names_out()) == 3 + n_numeric

    bad = rows.head(3).copy()
    bad["category"] = "unknown_service"
    with pytest.raises(ValueError):
        linear.predict(bad[CW.CITYWIDE_INPUT_COLUMNS])


def test_final_refit_excludes_test(city_features):
    rows = CW.final_city_rows(city_features)
    assert set(rows["split"]) == {"train", "validation"}
    assert rows["week_start"].max() == pd.Timestamp("2024-12-23")