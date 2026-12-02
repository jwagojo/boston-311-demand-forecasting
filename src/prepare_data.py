# Ingest the annual Boston 311 zip archives, clean them, and write a reproducible audit.
#
# The yearly zips in data/ (one CSV inside each) are read directly; nothing needs to be
# unzipped first.
#
# Run from the repository root:
#
#     python -m src.prepare_data
#
# Outputs
# -------
# data/processed/requests_clean.csv   cleaned selected requests (no addresses or free text)
# reports/data_audit.json             input manifest, exclusions, mappings, coverage, reconciliation
#
# The pipeline follows Section 5 of the project specification. It stops with a clear
# message (and writes a failed audit) on missing inputs, malformed schemas, missing
# case IDs, conflicting duplicate IDs, timestamps with UTC offsets, or unexpected
# neighborhood labels. It never alters observations to make a checkpoint pass.

from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from zipfile import ZipFile

import pandas as pd

from . import constants as C

DUP_FIELDS = ["case_enquiry_id", "open_dt", "raw_type", "neighborhood", "source"]

OFFSET_PATTERN = r"\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?\s*(?:Z|[+-]\d{2}(?::?\d{2})?)$"

EXACT_POTHOLE_LABEL = "Request for Pothole Repair"


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def rel(path) -> str:
    # Repository-relative path string for audit output (no machine-specific paths).
    try:
        return str(path.relative_to(C.REPO_ROOT))
    except ValueError:
        return str(path)


def sha256_of(path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def jsonable(value):
    # Convert pandas/numpy scalars and containers to plain JSON-safe types.
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        try:
            return value.item()
        except (ValueError, AttributeError):
            pass
    return value


def write_audit(audit: dict) -> None:
    C.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with C.DATA_AUDIT_PATH.open("w", encoding="utf-8") as handle:
        json.dump(jsonable(audit), handle, indent=2)
        handle.write("\n")


def fail(audit: dict, message: str) -> None:
    audit["status"] = "failed"
    audit["failure"] = message
    write_audit(audit)
    print(f"\nERROR: {message}\nPartial audit written to {rel(C.DATA_AUDIT_PATH)}", file=sys.stderr)
    raise SystemExit(1)


class RowAccounting:
    # Sequential row accounting: each exclusion is counted once, in the order applied.

    def __init__(self, raw_rows: int):
        self.steps = [{"step": "raw_rows", "description": "Rows in the annual files", "removed": 0, "rows_after": raw_rows}]
        self.current = raw_rows

    def remove(self, step: str, description: str, removed: int) -> None:
        removed = int(removed)
        self.current -= removed
        self.steps.append({"step": step, "description": description, "removed": removed, "rows_after": self.current})


# ----------------------------------------------------------------------------
# Ingestion
# ----------------------------------------------------------------------------
def sha256_of_stream(handle) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    for block in iter(lambda: handle.read(1024 * 1024), b""):
        digest.update(block)
        size += len(block)
    return digest.hexdigest(), size


def csv_member_of(archive: ZipFile, path) -> str:
    # Name of the single CSV inside a yearly zip (ignoring macOS metadata entries).
    members = [
        name
        for name in archive.namelist()
        if name.lower().endswith(".csv") and not name.startswith("__MACOSX/")
    ]
    if len(members) != 1:
        raise ValueError(f"Expected exactly one CSV in {rel(path)}, found {len(members)}: {members}")
    return members[0]


def read_annual_file(year: int, path) -> tuple[list[str], pd.DataFrame, dict]:
    # Read one yearly zip; return its header, the required columns, and file metadata.
    if not path.exists():
        raise FileNotFoundError(
            f"Missing source archive for {year}: {rel(path)}. "
            "The yearly zips are tracked in Git under data/; restore them with `git checkout -- data/` "
            "or download them from the source URL in src/constants.py."
        )

    with ZipFile(path) as archive:
        member = csv_member_of(archive, path)
        with archive.open(member) as handle:
            csv_sha256, csv_size = sha256_of_stream(handle)
        with archive.open(member) as handle:
            header = pd.read_csv(handle, nrows=0, encoding="utf-8-sig").columns.tolist()
        missing = [column for column in C.REQUIRED_COLUMNS if column not in header]
        if missing:
            raise ValueError(f"{rel(path)} ({member}) is missing required columns: {missing}")
        with archive.open(member) as handle:
            frame = pd.read_csv(
                handle,
                usecols=C.REQUIRED_COLUMNS,
                dtype=str,  # keeps case_enquiry_id as a string
                keep_default_na=False,
                encoding="utf-8-sig",
            )

    meta = {"csv_member": member, "csv_size_bytes": csv_size, "csv_sha256": csv_sha256}
    return header, frame, meta


def load_inputs(audit: dict) -> tuple[pd.DataFrame, dict]:
    # Read every configured annual file; return the selected-label rows and raw row counts.
    inputs = []
    parts = []
    raw_rows_by_year = {}
    selected_by_year_category = {}

    for year, path in C.SOURCE_FILES.items():
        print(f"Reading {rel(path)} ...")
        header, frame, meta = read_annual_file(year, path)
        raw_rows_by_year[year] = len(frame)

        opened = frame["open_dt"]
        non_empty = opened[opened != ""]
        inputs.append(
            {
                "year": year,
                "path": rel(path),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_of(path),
                **meta,
                "rows": len(frame),
                "fields": header,
                "open_dt_min": non_empty.min() if len(non_empty) else None,
                "open_dt_max": non_empty.max() if len(non_empty) else None,
            }
        )

        type_clean = frame["type"].str.strip()
        category = type_clean.map(C.LABEL_TO_CATEGORY)
        mask = category.notna()
        selected = frame.loc[mask].copy()
        selected["raw_type"] = type_clean[mask]
        selected["category"] = category[mask]
        selected["file_year"] = year
        selected = selected.drop(columns=["type"])
        parts.append(selected)
        selected_by_year_category[year] = selected["category"].value_counts().to_dict()

    selected_all = pd.concat(parts, ignore_index=True)

    audit["inputs"] = {
        "source_url": C.SOURCE_URL,
        "retrieval_date": C.RETRIEVAL_DATE,
        "note": (
            "Each entry is a yearly zip archive (sha256/size_bytes describe the zip) holding one CSV "
            "(csv_sha256/csv_size_bytes describe the CSV inside)."
        ),
        "files": inputs,
        "total_raw_rows": sum(raw_rows_by_year.values()),
    }
    return selected_all, {"raw_rows_by_year": raw_rows_by_year, "selected_by_year_category": selected_by_year_category}


# ----------------------------------------------------------------------------
# Cleaning
# ----------------------------------------------------------------------------
def clean(selected: pd.DataFrame, audit: dict, accounting: RowAccounting, stage_counts: dict) -> pd.DataFrame:
    # -- label coverage -------------------------------------------------------
    label_year = selected.groupby(["raw_type", "file_year"]).size()
    selected_by_label_year = {
        label: {int(year): int(n) for year, n in label_year.loc[label].items()}
        for label in label_year.index.get_level_values(0).unique()
    }
    absent = {
        label: [year for year in C.SOURCE_FILES if year not in selected_by_label_year.get(label, {})]
        for label in C.LABEL_TO_CATEGORY
    }
    audit["label_mapping"] = {
        "categories": {key: spec["raw_labels"] for key, spec in C.CATEGORIES.items()},
        "neighborhood_aliases": C.NEIGHBORHOOD_ALIASES,
        "neighborhood_exclusions": C.NEIGHBORHOOD_EXCLUSIONS,
        "selected_rows_by_raw_label_and_file_year": selected_by_label_year,
        "years_with_no_rows_by_configured_label": absent,
    }
    # `type` was replaced by the trimmed `raw_type` when rows were selected.
    audit["missingness_selected_rows"] = {
        column: int((selected["raw_type" if column == "type" else column].str.strip() == "").sum())
        for column in C.REQUIRED_COLUMNS
    }

    # -- 1. selection (already applied while reading) -------------------------
    accounting.remove(
        "filter_request_types",
        "Rows whose type is not one of the configured labels",
        accounting.current - len(selected),
    )

    # -- 2. missing IDs and duplicate IDs -------------------------------------
    blank_ids = int((selected["case_enquiry_id"].str.strip() == "").sum())
    if blank_ids:
        fail(audit, f"{blank_ids} selected rows have a blank case_enquiry_id; cannot audit duplicates.")

    deduped = selected.drop_duplicates(DUP_FIELDS, keep="first")
    exact_duplicates = len(selected) - len(deduped)
    conflict_mask = deduped.duplicated("case_enquiry_id", keep=False)
    conflicts = deduped.loc[conflict_mask].sort_values("case_enquiry_id")
    audit["duplicates"] = {
        "selected_rows": len(selected),
        "unique_case_ids": int(selected["case_enquiry_id"].nunique()),
        "duplicate_case_id_rows": int(selected.duplicated("case_enquiry_id", keep=False).sum()),
        "exact_duplicate_rows_removed": int(exact_duplicates),
        "conflicting_case_ids": int(conflicts["case_enquiry_id"].nunique()),
        "conflict_examples": conflicts.head(20)[DUP_FIELDS + ["file_year"]].to_dict("records"),
    }
    if len(conflicts):
        fail(
            audit,
            f"{conflicts['case_enquiry_id'].nunique()} case IDs appear with conflicting records "
            "(same ID, different fields). Resolve these before continuing; see conflict_examples.",
        )
    accounting.remove("exact_duplicates", "Exact duplicated selected rows", exact_duplicates)
    selected = deduped.reset_index(drop=True)

    # -- 3. timestamps --------------------------------------------------------
    raw_ts = selected["open_dt"].str.strip()
    offset_mask = raw_ts.str.contains(OFFSET_PATTERN, regex=True)
    if offset_mask.any():
        fail(
            audit,
            f"{int(offset_mask.sum())} open_dt values carry a UTC offset. The documented policy "
            "assumes naive Boston local wall-clock times; revisit the policy before continuing.",
        )
    ts = pd.to_datetime(raw_ts, format="ISO8601", errors="coerce")
    missing_ts = raw_ts == ""
    unparseable_ts = ts.isna() & ~missing_ts

    valid_ts = ts.dropna()
    ambiguous = int(valid_ts.dt.tz_localize(C.TIMEZONE, ambiguous="NaT", nonexistent="shift_forward").isna().sum())
    nonexistent = int(valid_ts.dt.tz_localize(C.TIMEZONE, ambiguous=True, nonexistent="NaT").isna().sum())
    audit["timestamps"] = {
        "policy": C.NAIVE_TIMESTAMP_POLICY,
        "timezone": C.TIMEZONE,
        "formats_observed": ["YYYY-MM-DD HH:MM:SS", "YYYY-MM-DD HH:MM:SS.fff"],
        "values_with_utc_offset": int(offset_mask.sum()),
        "missing": int(missing_ts.sum()),
        "unparseable": int(unparseable_ts.sum()),
        "ambiguous_dst_wall_times_kept": ambiguous,
        "nonexistent_dst_wall_times_kept": nonexistent,
        "note": (
            "Weekly grouping uses the local calendar date of the wall-clock time. Ambiguous and "
            "nonexistent DST times are kept and counted here; their calendar date is unaffected."
        ),
    }
    accounting.remove("missing_timestamp", "Missing open_dt", missing_ts.sum())
    accounting.remove("unparseable_timestamp", "Unparseable open_dt", unparseable_ts.sum())
    selected = selected.loc[ts.notna()].copy()
    selected["open_ts"] = ts[ts.notna()]

    # -- 4. neighborhoods: trim, alias, exclude, validate ---------------------
    trimmed = selected["neighborhood"].str.strip()
    alias_counts = trimmed[trimmed.isin(C.NEIGHBORHOOD_ALIASES)].value_counts().to_dict()
    reason_by_value = {value: reason for reason, value in C.NEIGHBORHOOD_EXCLUSIONS.items()}
    reason = trimmed.map(reason_by_value)
    canonical = trimmed.map(lambda value: C.NEIGHBORHOOD_ALIASES.get(value, value))
    selected["neighborhood"] = canonical

    exclusions = {}
    for reason_key in C.NEIGHBORHOOD_EXCLUSIONS:
        hit = reason == reason_key
        by_year = selected.loc[hit, "open_ts"].dt.year.value_counts().sort_index().to_dict()
        exclusions[reason_key] = {"total": int(hit.sum()), "by_year": {int(y): int(n) for y, n in by_year.items()}}
        accounting.remove(
            f"exclude_neighborhood_{reason_key}",
            f"Neighborhood excluded for project scope: {reason_key}",
            hit.sum(),
        )
    selected = selected.loc[reason.isna()].copy()

    unexpected = sorted(set(selected["neighborhood"]) - set(C.NEIGHBORHOODS))
    audit["neighborhoods"] = {
        "alias_rows_merged": alias_counts,
        "exclusions": exclusions,
        "unexpected_labels": unexpected,
    }
    if unexpected:
        fail(audit, f"Unexpected neighborhood labels after aliasing: {unexpected}")

    # -- 5. panel window ------------------------------------------------------
    start = pd.Timestamp(C.PANEL_START)
    end = pd.Timestamp(C.PANEL_END_EXCLUSIVE)
    before = selected["open_ts"] < start
    after = selected["open_ts"] >= end
    accounting.remove("before_panel_start", f"Opened before {C.PANEL_START} 00:00 local", before.sum())
    accounting.remove("after_panel_end", f"Opened at or after {C.PANEL_END_EXCLUSIVE} 00:00 local", after.sum())
    retained = selected.loc[~before & ~after].copy()

    missing_hoods = sorted(set(C.NEIGHBORHOODS) - set(retained["neighborhood"]))
    audit["neighborhoods"]["canonical_labels_absent_from_retained"] = missing_hoods
    audit["neighborhoods"]["retained_label_count"] = int(retained["neighborhood"].nunique())
    return retained


# ----------------------------------------------------------------------------
# Derived columns, output, coverage, reconciliation
# ----------------------------------------------------------------------------
def add_week_columns(retained: pd.DataFrame) -> pd.DataFrame:
    open_date = retained["open_ts"].dt.normalize()
    week_start = open_date - pd.to_timedelta(retained["open_ts"].dt.day_of_week, unit="D")
    out = retained.copy()
    out["open_date"] = open_date.dt.strftime("%Y-%m-%d")
    out["week_start"] = week_start.dt.strftime("%Y-%m-%d")
    out["week_end"] = (week_start + pd.Timedelta(days=6)).dt.strftime("%Y-%m-%d")
    return out


def write_clean(retained: pd.DataFrame) -> None:
    columns = [
        "case_enquiry_id",
        "open_dt",
        "open_date",
        "week_start",
        "week_end",
        "raw_type",
        "category",
        "neighborhood",
        "source",
    ]
    out = retained.sort_values(["open_ts", "case_enquiry_id"])[columns]
    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(C.REQUESTS_CLEAN_PATH, index=False)


def coverage(retained: pd.DataFrame, audit: dict) -> None:
    year = retained["open_ts"].dt.year
    month = retained["open_ts"].dt.to_period("M").astype(str)

    monthly = retained.groupby(["category", month]).size()
    yearly_label = retained.groupby(["raw_type", year]).size()
    yearly_cat = retained.groupby(["category", year]).size()

    def nested(series):
        out = {}
        for (outer, inner), n in series.items():
            out.setdefault(str(outer), {})[str(inner)] = int(n)
        return out

    audit["coverage"] = {
        "note": (
            "Zero in the weekly panel means no reports in a covered period. Street-cleaning volume is "
            "low until about spring 2012 (channel ramp-up); the team keeps those weeks in the panel "
            "and training data. Pothole volume mixes label types, and Pothole Repair (Internal) "
            "(employee-generated) exists only through 2016, which creates a break around 2016-2017."
        ),
        "monthly_requests_by_category": nested(monthly),
        "yearly_requests_by_category": nested(yearly_cat),
        "yearly_requests_by_raw_label": nested(yearly_label),
    }


def panel_reconciliation(retained: pd.DataFrame, audit: dict) -> None:
    weeks_with_data = retained["week_start"].nunique()
    audit["panel_reconciliation"] = {
        "retained_requests": len(retained),
        "retained_by_category": retained["category"].value_counts().to_dict(),
        "retained_by_neighborhood": retained["neighborhood"].value_counts().sort_index().to_dict(),
        "first_open": retained["open_ts"].min().isoformat(),
        "last_open": retained["open_ts"].max().isoformat(),
        "first_week_start": retained["week_start"].min(),
        "last_week_start": retained["week_start"].max(),
        "expected_first_week_start": C.PANEL_START.isoformat(),
        "expected_last_week_start": (C.PANEL_END_EXCLUSIVE - pd.Timedelta(days=7).to_pytimedelta()).isoformat(),
        "expected_weeks": C.N_WEEKS,
        "expected_panel_rows": C.N_PANEL_ROWS,
        "expected_supervised_rows": C.N_SUPERVISED_ROWS,
        "distinct_weeks_with_requests": int(weeks_with_data),
        "every_panel_week_has_requests": bool(weeks_with_data == C.N_WEEKS),
        "split_weeks": {name: spec["weeks"] for name, spec in C.SPLITS.items()},
        "expected_count_sum_note": "The panel count sum equals retained_requests; the weekly panel is built in build_features.",
    }


def check(name: str, expected, observed) -> dict:
    return {"check": name, "expected": expected, "observed": int(observed), "match": bool(expected == observed)}


def reconcile_2023_2025(retained: pd.DataFrame, stage_counts: dict, audit: dict) -> None:
    ref = C.RECONCILIATION_2023_2025
    scope = ref["project_scope"]
    years = range(2023, 2026)

    raw_rows = sum(stage_counts["raw_rows_by_year"][y] for y in years)
    selected = {"pothole_repair": 0, "street_cleaning": 0, "missed_waste_collection": 0}
    for y in years:
        for category, n in stage_counts["selected_by_year_category"][y].items():
            selected[category] += n

    window = retained[(retained["open_ts"] >= pd.Timestamp(C.RECONCILE_START)) & (retained["open_ts"] < pd.Timestamp(C.RECONCILE_END_EXCLUSIVE))]
    final = window["category"].value_counts().to_dict()
    non_exact_pothole = int(((window["category"] == "pothole_repair") & (window["raw_type"] != EXACT_POTHOLE_LABEL)).sum())

    project_scope_checks = [
        check("raw rows 2023-2025", ref["raw_rows"], raw_rows),
        check("selected rows before exclusions", scope["selected_rows"], sum(selected.values())),
        check("selected pothole rows", scope["selected_pothole"], selected["pothole_repair"]),
        check("selected street-cleaning rows", scope["selected_street_cleaning"], selected["street_cleaning"]),
        check("selected missed-collection rows", scope["selected_missed_waste_collection"], selected["missed_waste_collection"]),
        check("final retained requests", scope["final_retained"], len(window)),
        check("final pothole requests", scope["final_pothole"], final.get("pothole_repair", 0)),
        check("final street-cleaning requests", scope["final_street_cleaning"], final.get("street_cleaning", 0)),
        check("final missed-collection requests", scope["final_missed_waste_collection"], final.get("missed_waste_collection", 0)),
    ]
    exact = ref["exact_pothole_label_only"]
    exact_label_checks = [
        check("final retained requests (exact pothole label only)", exact["final_retained"], len(window) - non_exact_pothole),
        check("final pothole requests (exact pothole label only)", exact["final_pothole"], final.get("pothole_repair", 0) - non_exact_pothole),
    ]
    audit["reconciliation_2023_2025"] = {
        "note": (
            "Sub-period checks only (2023-01-02 through 2025-12-28). These are reference values from the "
            "original audit, not full-range expectations. A mismatch is reported, never forced to pass."
        ),
        "project_scope_three_pothole_labels": project_scope_checks,
        "exact_pothole_label_only": exact_label_checks,
        "all_match": all(c["match"] for c in project_scope_checks + exact_label_checks),
    }


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main() -> None:
    audit = {
        "status": "running",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": {"python": platform.python_version(), "pandas": pd.__version__},
        "panel": {
            "start": C.PANEL_START.isoformat(),
            "end_exclusive": C.PANEL_END_EXCLUSIVE.isoformat(),
            "timezone": C.TIMEZONE,
            "expected_weeks": C.N_WEEKS,
        },
    }

    try:
        selected, stage_counts = load_inputs(audit)
    except (FileNotFoundError, ValueError) as error:
        fail(audit, str(error))

    accounting = RowAccounting(audit["inputs"]["total_raw_rows"])
    retained = clean(selected, audit, accounting, stage_counts)
    accounting.steps.append({"step": "retained", "description": "Retained requests", "removed": 0, "rows_after": len(retained)})
    audit["row_accounting"] = accounting.steps

    retained = add_week_columns(retained)
    write_clean(retained)
    coverage(retained, audit)
    panel_reconciliation(retained, audit)
    reconcile_2023_2025(retained, stage_counts, audit)

    audit["outputs"] = {"requests_clean": rel(C.REQUESTS_CLEAN_PATH), "data_audit": rel(C.DATA_AUDIT_PATH)}
    audit["status"] = "ok"
    write_audit(audit)

    # ---- console summary ----------------------------------------------------
    print("\nRow accounting (sequential):")
    for step in accounting.steps:
        print(f"  {step['step']:<32} removed {step['removed']:>9,}   rows after {step['rows_after']:>9,}")
    print(f"\nRetained {len(retained):,} requests across {retained['neighborhood'].nunique()} neighborhoods.")
    print("Retained by category:", audit["panel_reconciliation"]["retained_by_category"])

    recon = audit["reconciliation_2023_2025"]
    print("\n2023-2025 reconciliation (project scope):")
    for item in recon["project_scope_three_pothole_labels"] + recon["exact_pothole_label_only"]:
        flag = "OK  " if item["match"] else "DIFF"
        print(f"  [{flag}] {item['check']}: expected {item['expected']:,}, observed {item['observed']:,}")

    print(f"\nWrote {rel(C.REQUESTS_CLEAN_PATH)}")
    print(f"Wrote {rel(C.DATA_AUDIT_PATH)}")


if __name__ == "__main__":
    main()
