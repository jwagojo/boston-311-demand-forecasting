# Training contracts: grids, encoding, selection rules, and leakage guards.

import numpy as np
import pandas as pd
import pytest

from src import build_features as B
from src import constants as C
from src import train as T


@pytest.fixture(scope="module")
def features():
    rng = np.random.default_rng(0)
    panel = B.panel_index().to_frame(index=False)
    panel["request_count"] = rng.poisson(15, len(panel))
    panel["week_end"] = panel["week_start"] + pd.Timedelta(days=6)
    return B.build_features(panel)


@pytest.fixture(scope="module")
def sample(features):
    return features[features["split"] == "train"].sample(2_000, random_state=0)


def test_grid_sizes_match_the_spec():
    assert len(T.expand_grid(T.GRIDS["linear_regression"])) == 1
    assert len(T.expand_grid(T.GRIDS["random_forest"])) == 9
    assert len(T.expand_grid(T.GRIDS["gradient_boosting"])) == 8


def test_grid_expansion_is_stable_and_complete():
    grid = {"a": [1, 2], "b": [10, 20]}
    assert T.expand_grid(grid) == [
        {"a": 1, "b": 10}, {"a": 1, "b": 20}, {"a": 2, "b": 10}, {"a": 2, "b": 20},
    ]


def test_linear_uses_full_rank_encoding_and_trees_keep_all_levels(sample):
    linear = T.make_pipeline("linear_regression", {}).fit(sample[T.MODEL_INPUT_COLUMNS], sample["target"])
    forest = T.make_pipeline("random_forest", {"n_estimators": 5}).fit(sample[T.MODEL_INPUT_COLUMNS], sample["target"])
    n_numeric = len(B.FEATURE_COLUMNS)
    assert len(linear.named_steps["preprocess"].get_feature_names_out()) == (17 - 1) + (3 - 1) + n_numeric
    assert len(forest.named_steps["preprocess"].get_feature_names_out()) == 17 + 3 + n_numeric


def test_unknown_neighborhood_is_rejected(sample):
    pipeline = T.make_pipeline("linear_regression", {}).fit(sample[T.MODEL_INPUT_COLUMNS], sample["target"])
    bad = sample.head(5).copy()
    bad["neighborhood"] = "Atlantis"
    with pytest.raises(ValueError):
        pipeline.predict(bad[T.MODEL_INPUT_COLUMNS])


def test_forbidden_columns_never_reach_the_model():
    assert not set(C.FORBIDDEN_PREDICTORS) & set(T.MODEL_INPUT_COLUMNS)
    assert "target" not in T.MODEL_INPUT_COLUMNS
    assert "split" not in T.MODEL_INPUT_COLUMNS


def test_final_fit_excludes_test(features):
    rows = T.final_fit_rows(features)
    assert set(rows["split"]) == {"train", "validation"}
    assert rows["week_start"].max() == pd.Timestamp("2024-12-23")


def test_selection_takes_the_lowest_mae_and_the_first_on_ties():
    log = pd.DataFrame(
        {
            "run_id": ["a_01", "a_02", "b_01", "b_02"],
            "family": ["a", "a", "b", "b"],
            "mae": [2.0, 2.0, 1.5, 1.7],
        }
    )
    out = T.select_models(log)
    assert out["selected"].tolist() == [True, False, True, False]
    assert out.loc[out["champion"], "run_id"].tolist() == ["b_01"]


def test_random_forest_is_reproducible(sample):
    params = {"n_estimators": 10, "max_depth": 5, "min_samples_leaf": 5}
    first = T.make_pipeline("random_forest", params).fit(sample[T.MODEL_INPUT_COLUMNS], sample["target"])
    second = T.make_pipeline("random_forest", params).fit(sample[T.MODEL_INPUT_COLUMNS], sample["target"])
    np.testing.assert_allclose(
        first.predict(sample[T.MODEL_INPUT_COLUMNS]), second.predict(sample[T.MODEL_INPUT_COLUMNS])
    )


def test_prediction_frame_keeps_raw_and_clips_negatives(sample):
    rows = sample.head(3)
    frame = T.prediction_frame(rows, "A_test_01", "linear_regression", np.array([-2.0, 0.5, 4.0]))
    assert frame["prediction_raw"].tolist() == [-2.0, 0.5, 4.0]
    assert frame["prediction"].tolist() == [0.0, 0.5, 4.0]
    assert list(frame.columns) == T.PREDICTION_COLUMNS
    assert frame["actual_count"].tolist() == rows["target"].tolist()


def test_search_only_scores_validation_rows(features):
    rows = features[features["split"] == "validation"].head(10)
    frame = T.prediction_frame(rows, "A_test_01", "random_forest", np.zeros(10))
    assert set(frame["split"]) == {"validation"}