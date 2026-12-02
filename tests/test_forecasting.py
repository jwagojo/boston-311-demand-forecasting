# Baseline and metric contracts.

import numpy as np
import pandas as pd
import pytest

from src import baselines as BL
from src import constants as C
from src.metrics import RUN_COLUMNS, citywide_weekly_totals, improvement_pct, score


@pytest.fixture
def tiny_features():
    return pd.DataFrame(
        {
            "split": ["validation", "validation"],
            "week_start": pd.to_datetime(["2023-01-02", "2023-01-02"]),
            "week_end": pd.to_datetime(["2023-01-08", "2023-01-08"]),
            "neighborhood": ["Back Bay", "Roxbury"],
            "category": ["pothole_repair", "pothole_repair"],
            "target": [5, 0],
            "lag_1": [3, 0],
            "rolling_mean_4": [2.5, 1.0],
        }
    )


def test_baseline_predictions_use_the_right_columns(tiny_features):
    predictions = BL.make_predictions(tiny_features)
    persistence = predictions[predictions["model"] == "persistence"]
    four_week = predictions[predictions["model"] == "four_week_mean"]
    assert persistence["prediction"].tolist() == [3.0, 0.0]
    assert four_week["prediction"].tolist() == [2.5, 1.0]
    assert list(predictions.columns) == BL.PREDICTION_COLUMNS


def test_metrics_match_hand_calculation(tiny_features):
    predictions = BL.make_predictions(tiny_features)
    table = score(predictions, RUN_COLUMNS).set_index("model")
    # persistence errors: 3-5 = -2 and 0-0 = 0
    assert table.loc["persistence", "mae"] == pytest.approx(1.0)
    assert table.loc["persistence", "rmse"] == pytest.approx(np.sqrt(2.0))
    assert table.loc["persistence", "mean_signed_error"] == pytest.approx(-1.0)
    assert table.loc["persistence", "fraction_underpredicted"] == pytest.approx(0.5)
    # four-week-mean errors: 2.5-5 = -2.5 and 1-0 = 1
    assert table.loc["four_week_mean", "mae"] == pytest.approx(1.75)
    assert table.loc["four_week_mean", "rmse"] == pytest.approx(np.sqrt(3.625))


def test_negative_predictions_are_clipped_but_raw_is_kept(tiny_features):
    tiny_features.loc[0, "lag_1"] = -4
    predictions = BL.make_predictions(tiny_features)
    row = predictions[(predictions["model"] == "persistence")].iloc[0]
    assert row["prediction_raw"] == -4.0
    assert row["prediction"] == 0.0


def test_improvement_pct_handles_zero_denominator():
    assert improvement_pct(2.0, 1.5) == pytest.approx(25.0)
    assert np.isnan(improvement_pct(0.0, 1.0))


def test_citywide_totals_sum_neighborhood_rows(tiny_features):
    predictions = BL.make_predictions(tiny_features)
    totals = citywide_weekly_totals(predictions)
    persistence = totals[totals["model"] == "persistence"].iloc[0]
    assert persistence["actual_count"] == 5
    assert persistence["prediction"] == 3.0


def test_train_split_is_never_scored(tiny_features):
    tiny_features.loc[0, "split"] = "train"
    predictions = BL.make_predictions(tiny_features)
    assert set(predictions["split"]) == {"validation"}


@pytest.fixture(scope="module")
def real_predictions():
    if not C.FEATURES_PATH.exists():
        pytest.skip("Run `python -m src.build_features` first.")
    return BL.make_predictions(BL.load_features())


def test_real_baseline_rows_and_uniqueness(real_predictions):
    assert len(real_predictions) == 2 * (5_355 + 2_652)
    assert real_predictions.groupby(["split", "model"]).size().to_dict() == {
        ("test", "four_week_mean"): 2_652,
        ("test", "persistence"): 2_652,
        ("validation", "four_week_mean"): 5_355,
        ("validation", "persistence"): 5_355,
    }


def test_real_persistence_equals_lag_1(real_predictions):
    features = BL.load_features()
    merged = real_predictions[real_predictions["model"] == "persistence"].merge(
        features, on=["split", "week_start", "neighborhood", "category"]
    )
    assert (merged["prediction"] == merged["lag_1"]).all()
    assert (merged["actual_count"] == merged["target"]).all()