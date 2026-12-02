# Shape and vocabulary checks on the real panel and feature table.

import pandas as pd
import pytest

from src import build_features as B
from src import constants as C


@pytest.fixture(scope="module")
def requests():
    if not C.REQUESTS_CLEAN_PATH.exists():
        pytest.skip("Run `python -m src.prepare_data` first.")
    return B.load_requests()


@pytest.fixture(scope="module")
def panel(requests):
    return B.build_panel(requests)


@pytest.fixture(scope="module")
def features(panel):
    return B.build_features(panel)


def test_panel_dimensions(panel):
    assert len(panel) == C.N_PANEL_ROWS == 38_556
    assert panel["week_start"].nunique() == C.N_WEEKS == 756
    assert panel["neighborhood"].nunique() == 17
    assert panel["category"].nunique() == 3


def test_panel_is_complete_and_unique(panel):
    keys = ["week_start", "neighborhood", "category"]
    assert not panel.duplicated(keys).any()
    assert (panel.groupby(keys).size() == 1).all()


def test_panel_counts_are_nonnegative_integers_and_reconcile(panel, requests):
    assert (panel["request_count"] >= 0).all()
    assert pd.api.types.is_integer_dtype(panel["request_count"])
    assert panel["request_count"].sum() == len(requests)


def test_weeks_are_mondays_and_week_end_is_sunday(panel):
    assert (panel["week_start"].dt.dayofweek == 0).all()
    assert (panel["week_end"].dt.dayofweek == 6).all()
    assert ((panel["week_end"] - panel["week_start"]).dt.days == 6).all()


def test_vocabularies(panel, features):
    assert set(panel["neighborhood"]) == set(C.NEIGHBORHOODS)
    assert set(panel["category"]) == set(C.CATEGORIES)
    assert set(features["neighborhood"]) == set(C.NEIGHBORHOODS)


def test_supervised_dimensions(features):
    assert len(features) == C.N_SUPERVISED_ROWS == 38_352
    assert features[B.GROUP_COLUMNS].drop_duplicates().shape[0] == C.N_GROUPS == 51
    assert features["week_start"].min() == pd.Timestamp("2011-08-01")
    assert features["week_start"].max() == pd.Timestamp("2025-12-22")


def test_split_sizes(features):
    sizes = features["split"].value_counts().to_dict()
    assert sizes == {"train": 595 * 51, "validation": 105 * 51, "test": 52 * 51}


def test_no_missing_values_and_target_nonnegative(features):
    assert not features.isna().any().any()
    assert (features["target"] >= 0).all()


def test_forbidden_columns_are_not_predictors():
    assert not set(C.FORBIDDEN_PREDICTORS) & set(B.FEATURE_COLUMNS)
    assert "target" not in B.FEATURE_COLUMNS
    assert "case_enquiry_id" not in B.FEATURE_COLUMNS