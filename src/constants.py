# Single source of truth for project settings.
#
# Every module imports from here; no other module repeats these values.
# All paths are built relative to the repository root.

from datetime import date, timedelta
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

SEED = 42

SOURCE_URL = "https://data.boston.gov/dataset/311-service-requests"
# The retrieval date of the supplied snapshot is unknown; do not invent one.
RETRIEVAL_DATE = None

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
# Yearly source archives (tracked in Git). Each zip holds exactly one CSV.
ARCHIVE_DIR = REPO_ROOT / "data"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
REPORTS_DIR = REPO_ROOT / "reports"
METRICS_DIR = REPORTS_DIR / "metrics"
PREDICTIONS_DIR = REPORTS_DIR / "predictions"
FIGURES_DIR = REPORTS_DIR / "figures"
MODELS_DIR = REPO_ROOT / "models"

DATA_AUDIT_PATH = REPORTS_DIR / "data_audit.json"
REQUESTS_CLEAN_PATH = PROCESSED_DIR / "requests_clean.csv"
WEEKLY_COUNTS_PATH = PROCESSED_DIR / "weekly_counts.csv"
FEATURES_PATH = PROCESSED_DIR / "features.csv"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"

BASELINE_PREDICTIONS_PATH = PREDICTIONS_DIR / "baseline_predictions.csv"
BASELINE_METRICS_PATH = METRICS_DIR / "baseline_metrics.csv"
BASELINE_METRICS_BY_CATEGORY_PATH = METRICS_DIR / "baseline_metrics_by_category.csv"
BASELINE_METRICS_BY_NEIGHBORHOOD_PATH = METRICS_DIR / "baseline_metrics_by_neighborhood.csv"
BASELINE_METRICS_CITYWIDE_PATH = METRICS_DIR / "baseline_metrics_citywide.csv"

MODEL_FAMILIES = ["linear_regression", "random_forest", "gradient_boosting"]

APPROACH_A_SEARCH_LOG_PATH = METRICS_DIR / "approach_a_validation_search.csv"
APPROACH_A_VALIDATION_PREDICTIONS_PATH = PREDICTIONS_DIR / "approach_a_validation_predictions.csv"
APPROACH_A_VALIDATION_METRICS_PATH = METRICS_DIR / "approach_a_validation_metrics.csv"
APPROACH_A_VALIDATION_BY_CATEGORY_PATH = METRICS_DIR / "approach_a_validation_by_category.csv"
APPROACH_A_VALIDATION_BY_NEIGHBORHOOD_PATH = METRICS_DIR / "approach_a_validation_by_neighborhood.csv"

APPROACH_B_SEARCH_LOG_PATH = METRICS_DIR / "approach_b_validation_search.csv"
APPROACH_B_VALIDATION_PREDICTIONS_PATH = PREDICTIONS_DIR / "approach_b_validation_predictions.csv"
APPROACH_B_VALIDATION_METRICS_PATH = METRICS_DIR / "approach_b_validation_metrics.csv"
APPROACH_B_VALIDATION_BY_CATEGORY_PATH = METRICS_DIR / "approach_b_validation_by_category.csv"
APPROACH_B_VALIDATION_BY_NEIGHBORHOOD_PATH = METRICS_DIR / "approach_b_validation_by_neighborhood.csv"
APPROACH_COMPARISON_PATH = METRICS_DIR / "approach_comparison_validation.csv"
# Held-out evaluation on the 2025 test year (src.evaluate).
TEST_PREDICTIONS_PATH = PREDICTIONS_DIR / "test_predictions.csv"
TEST_METRICS_PATH = METRICS_DIR / "test_metrics.csv"
TEST_METRICS_BY_CATEGORY_PATH = METRICS_DIR / "test_metrics_by_category.csv"
TEST_METRICS_BY_NEIGHBORHOOD_PATH = METRICS_DIR / "test_metrics_by_neighborhood.csv"
TEST_METRICS_CITYWIDE_PATH = METRICS_DIR / "test_metrics_citywide.csv"
TEST_COMPARISON_PATH = METRICS_DIR / "test_comparison.csv"

# Extra check on 2026 legacy-system records (src.evaluate_2026).
# The legacy zip matches the yearly archives. The other zip is the new 311 system
# and is used only to find the date our categories leave the legacy system.
LEGACY_2026_PATH = ARCHIVE_DIR / "311ServiceRequests-2026.csv.zip"
NEW_SYSTEM_PATH = ARCHIVE_DIR / "311ServiceRequests-2026NewRequest.csv.zip"
# New-system service names that continue our categories. Street cleaning has no clean match.
NEW_SYSTEM_SERVICE_NAMES = {
    "pothole_repair": "Pothole",
    "missed_waste_collection": "Missed Waste Pick-up",
}
VOLUME_REFERENCE_YEARS = range(2019, 2026)
EVAL_2026_PREDICTIONS_PATH = PREDICTIONS_DIR / "eval_2026_predictions.csv"
EVAL_2026_METRICS_PATH = METRICS_DIR / "eval_2026_metrics.csv"
EVAL_2026_BY_CATEGORY_PATH = METRICS_DIR / "eval_2026_by_category.csv"
EVAL_2026_CITYWIDE_PATH = METRICS_DIR / "eval_2026_citywide.csv"
EVAL_2026_VOLUME_CHECK_PATH = METRICS_DIR / "eval_2026_volume_check.csv"

def approach_b_model_path(family: str) -> Path:
    return MODELS_DIR / f"approach_b_{family}.joblib"


def approach_a_model_path(family: str) -> Path:
    return MODELS_DIR / f"approach_a_{family}.joblib"

# ----------------------------------------------------------------------------
# Source files: exactly one annual zip archive per year, each containing one CSV.
# The zips are the system of record. They are byte-for-byte the same data as the
# unzipped CSVs previously kept in data/raw/ (verified by SHA-256 of each CSV).
# ----------------------------------------------------------------------------
FIRST_YEAR = 2011
LAST_YEAR = 2025
SOURCE_FILES = {
    year: ARCHIVE_DIR / f"lagan_311_open_data_{year}_rvsd3.csv.zip"
    for year in range(FIRST_YEAR, LAST_YEAR + 1)
}

# Columns read from the source. case_enquiry_id is for duplicate detection only
# and is never a predictor.
REQUIRED_COLUMNS = ["case_enquiry_id", "open_dt", "type", "neighborhood", "source"]

# Never use these as predictors: not known at forecast time.
FORBIDDEN_PREDICTORS = ["closed_dt", "sla_target_dt", "closure_reason", "case_status", "on_time"]

# ----------------------------------------------------------------------------
# Categories. Raw `type` labels are matched exactly after trimming whitespace.
# The pothole category intentionally has three raw labels (team decision,
# November 30, 2026).
# ----------------------------------------------------------------------------
CATEGORIES = {
    "pothole_repair": {
        "display": "Pothole repair",
        "raw_labels": [
            "Request for Pothole Repair",
            "Pothole Repair (Internal)",
            "BWSC Pothole",
        ],
    },
    "street_cleaning": {
        "display": "Street cleaning",
        "raw_labels": ["Requests for Street Cleaning"],
    },
    "missed_waste_collection": {
        "display": "Missed waste collection",
        "raw_labels": ["Missed Trash/Recycling/Yard Waste/Bulk Item"],
    },
}

# raw label -> category key
LABEL_TO_CATEGORY = {
    label: key for key, spec in CATEGORIES.items() for label in spec["raw_labels"]
}

# ----------------------------------------------------------------------------
# Neighborhoods
# ----------------------------------------------------------------------------
NEIGHBORHOOD_ALIASES = {
    "Allston": "Allston / Brighton",
    "Brighton": "Allston / Brighton",
    "Mattapan": "Greater Mattapan",
    "South Boston": "South Boston / South Boston Waterfront",
}

# Excluded for the agreed project scope; counted separately and disclosed.
# reason -> raw value after trimming
NEIGHBORHOOD_EXCLUSIONS = {
    "blank": "",
    "boston": "Boston",
    "chestnut_hill": "Chestnut Hill",
}

NEIGHBORHOODS = [
    "Allston / Brighton",
    "Back Bay",
    "Beacon Hill",
    "Charlestown",
    "Dorchester",
    "Downtown / Financial District",
    "East Boston",
    "Fenway / Kenmore / Audubon Circle / Longwood",
    "Greater Mattapan",
    "Hyde Park",
    "Jamaica Plain",
    "Mission Hill",
    "Roslindale",
    "Roxbury",
    "South Boston / South Boston Waterfront",
    "South End",
    "West Roxbury",
]

# ----------------------------------------------------------------------------
# Time and panel
# ----------------------------------------------------------------------------
TIMEZONE = "America/New_York"
# Observed `open_dt` values carry no UTC offset (formats "YYYY-MM-DD HH:MM:SS"
# and "YYYY-MM-DD HH:MM:SS.fff"), so they are treated as Boston local
# wall-clock times, not UTC.
NAIVE_TIMESTAMP_POLICY = "local_wall_clock"

# First complete Monday-Sunday week of the data (the data starts Friday 2011-07-01).
PANEL_START = date(2011, 7, 4)
# Exclusive upper bound: Monday 2025-12-29 00:00 local. The last week starts 2025-12-22.
PANEL_END_EXCLUSIVE = date(2025, 12, 29)

N_WEEKS = (PANEL_END_EXCLUSIVE - PANEL_START).days // 7  # 756
N_PANEL_ROWS = N_WEEKS * len(NEIGHBORHOODS) * len(CATEGORIES)  # 38,556

LAGS = [1, 2, 3, 4]
ROLLING_WINDOWS = [2, 4]
WARMUP_WEEKS = max(LAGS)  # first four panel weeks are dropped from supervised rows
N_GROUPS = len(NEIGHBORHOODS) * len(CATEGORIES)  # 51
N_SUPERVISED_ROWS = (N_WEEKS - WARMUP_WEEKS) * N_GROUPS  # 38,352

# ----------------------------------------------------------------------------
# Chronological splits, by TARGET week Monday. The partition is assigned by the
# target week's Sunday year, so Dec 26, 2022 -> validation and Dec 30, 2024 -> test.
# ----------------------------------------------------------------------------
SPLITS = {
    "train": {"first_monday": date(2011, 8, 1), "last_monday": date(2022, 12, 19), "weeks": 595},
    "validation": {"first_monday": date(2022, 12, 26), "last_monday": date(2024, 12, 23), "weeks": 105},
    "test": {"first_monday": date(2024, 12, 30), "last_monday": date(2025, 12, 22), "weeks": 52},
}

# ----------------------------------------------------------------------------
# Modeling
# ----------------------------------------------------------------------------
CLIP_NEGATIVE_PREDICTIONS = True
SELECTION_METRIC = "mae"

RANDOM_FOREST_GRID = {
    "n_estimators": [300],
    "max_depth": [5, 10, None],
    "min_samples_leaf": [2, 5, 10],
}
GRADIENT_BOOSTING_GRID = {
    "n_estimators": [100, 200],
    "learning_rate": [0.03, 0.1],
    "max_depth": [2, 3],
}

# ----------------------------------------------------------------------------
# Reconciliation checkpoints for the 2023-01-02 .. 2025-12-28 sub-period ONLY.
# Reference values, not results. Never alter data to make these pass.
# ----------------------------------------------------------------------------
RECONCILE_START = date(2023, 1, 2)
RECONCILE_END_EXCLUSIVE = date(2025, 12, 29)
RECONCILIATION_2023_2025 = {
    "raw_rows": 890_640,
    # Original audit: only "Request for Pothole Repair" for pothole.
    "exact_pothole_label_only": {"final_retained": 127_600, "final_pothole": 32_060},
    # Project scope: three pothole labels.
    "project_scope": {
        "selected_rows": 132_180,
        "selected_pothole": 33_786,
        "selected_street_cleaning": 65_241,
        "selected_missed_waste_collection": 33_153,
        "final_retained": 127_868,
        "final_pothole": 32_328,
        "final_street_cleaning": 62_963,
        "final_missed_waste_collection": 32_577,
    },
}


def validate_constants() -> None:
    # Fail clearly if the constants are internally inconsistent.
    problems = []

    if PANEL_START.weekday() != 0:
        problems.append(f"PANEL_START {PANEL_START} is not a Monday")
    if PANEL_END_EXCLUSIVE.weekday() != 0:
        problems.append(f"PANEL_END_EXCLUSIVE {PANEL_END_EXCLUSIVE} is not a Monday")
    if (PANEL_END_EXCLUSIVE - PANEL_START).days % 7 != 0:
        problems.append("Panel range is not a whole number of weeks")
    if len(NEIGHBORHOODS) != 17 or len(set(NEIGHBORHOODS)) != 17:
        problems.append("Neighborhood vocabulary must have exactly 17 unique labels")
    for alias, target in NEIGHBORHOOD_ALIASES.items():
        if target not in NEIGHBORHOODS:
            problems.append(f"Alias {alias!r} maps to unknown neighborhood {target!r}")
    if len(LABEL_TO_CATEGORY) != sum(len(c["raw_labels"]) for c in CATEGORIES.values()):
        problems.append("A raw label is assigned to more than one category")

    # Split weeks must be contiguous, Monday-based, and cover every supervised target week.
    first_target = PANEL_START + timedelta(weeks=WARMUP_WEEKS)
    expected_next = first_target
    total_weeks = 0
    for name, split in SPLITS.items():
        first, last = split["first_monday"], split["last_monday"]
        if first.weekday() != 0 or last.weekday() != 0:
            problems.append(f"Split {name} bounds must be Mondays")
        weeks = (last - first).days // 7 + 1
        if weeks != split["weeks"]:
            problems.append(f"Split {name} spans {weeks} weeks, expected {split['weeks']}")
        if first != expected_next:
            problems.append(f"Split {name} starts {first}, expected {expected_next}")
        expected_next = last + timedelta(weeks=1)
        total_weeks += weeks
    if total_weeks != N_WEEKS - WARMUP_WEEKS:
        problems.append(f"Split weeks sum to {total_weeks}, expected {N_WEEKS - WARMUP_WEEKS}")
    if expected_next != PANEL_END_EXCLUSIVE:
        problems.append(f"Last split ends before {PANEL_END_EXCLUSIVE} (next Monday is {expected_next})")

    # Partition rule: the target week's Sunday year assigns the split.
    sunday_of = lambda monday: monday + timedelta(days=6)  # noqa: E731
    if sunday_of(SPLITS["validation"]["first_monday"]).year != 2023:
        problems.append("Dec 26, 2022 must fall in validation (its Sunday is in 2023)")
    if sunday_of(SPLITS["test"]["first_monday"]).year != 2025:
        problems.append("Dec 30, 2024 must fall in test (its Sunday is in 2025)")

    if problems:
        raise ValueError("Invalid constants:\n  - " + "\n  - ".join(problems))


validate_constants()
