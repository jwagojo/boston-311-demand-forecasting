# Predicting Boston 311 neighborhood service demand

Forecast next week's 311 request counts for 17 Boston neighborhoods and three services: pothole repair, street cleaning, and missed waste collection. The question is whether a model that uses each neighborhood's own recent history predicts better than forecasting the citywide total and splitting it by fixed neighborhood shares.

The main result uses 2011–2025. Models are chosen on 2023–2024 and scored once on 2025. Early 2026 is a separate check on the old 311 system, before the new system begins on 2026-06-23. Nothing is retuned after looking at 2025 or 2026.

## Result

On the 2025 test year, requests per neighborhood, category, and week:

Approach A - Neighborhood (Local)
Approach B - Citywide, then using fixed partition on certain neighborhoods.

| Model | MAE |
| --- | ---: |
| Approach A, random forest (champion) | 5.43 |
| Approach A, gradient boosting | 5.44 |
| Approach A, linear regression | 5.50 |
| Four-week mean | 5.57 |
| Approach B, gradient boosting | 6.25 |
| Persistence (last week) | 6.50 |

Neighborhood history beats both baselines and beats the citywide split. The gain over the four-week mean is small, about 0.14 requests, and it holds up under a week-level interval. Approach B is worse than the four-week mean. The same ranking appeared on validation.

The early-2026 legacy check (2025-12-29 through 2026-06-15, 25 weeks) is busier, so the errors are larger. Approach A is still best (MAE about 7.3) and still beats the four-week mean (7.98). Approach B does not. That check is not used to change the champion.

## Setup

The project was run with Python 3.15. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The yearly inputs for 2011–2025 are the zip files `data/lagan_311_open_data_<year>_rvsd3.csv.zip`. Each zip contains one CSV. Do not unzip them, and do not use the duplicate `data/raw/...2016... (1).csv` if you keep unzipped copies.

The two 2026 files are optional and are used only by the extra check and the next-week command:

- `data/311ServiceRequests-2026.csv.zip` is the old system.
- `data/311ServiceRequests-2026NewRequest.csv.zip` is the new system.

Run modules from the repository root with `python -m src.<name>`. Running `python src/<name>.py` fails because the package uses relative imports.

## Commands

One command reruns the whole study. Training takes several minutes. The 2025 test scores are produced last and are not used to pick a model.

```bash
python -m src.pipeline
python -m pytest -q
```

The pipeline runs these steps:

| Command | What it does |
| --- | --- |
| `python -m src.prepare_data` | Reads the 2011–2025 zips, keeps the three services, merges neighborhood aliases, drops blank, Boston, and Chestnut Hill rows, and writes `data/processed/requests_clean.csv` and `reports/data_audit.json`. |
| `python -m src.build_features` | Builds the weekly panel and the feature table. Predictors use only earlier weeks. |
| `python -m src.baselines` | Scores persistence and the four-week mean. |
| `python -m src.train` | Fits Approach A on 2011–2022, picks each family by validation MAE, and refits the chosen models on 2011–2024. |
| `python -m src.citywide` | Fits Approach B, the citywide forecast split by shares from the fit period only. |
| `python -m src.evaluate` | Scores the saved models once on 2025. |

Two commands are not part of the pipeline:

```bash
python -m src.evaluate_2026
python -m src.predict
```

`evaluate_2026` scores the saved models on complete weeks that are still entirely on the old 311 system. `predict` tries to forecast the next Monday–Sunday week after that history. With these files the next week is 2026-06-22 through 2026-06-28, and the new system already has a matching request on 2026-06-23. The command stops and does not write a forecast, because part of that week is no longer in the old system. Treating the gap as zero requests would be wrong.

The scripts `src/prep_pothole_repair.py`, `src/prep_street_cleaning.py`, `src/prep_missed_trash.py`, and `src/clean_neighborhoods.py` are older one-category extracts. The pipeline does not read them.

## Data rules

Weeks run Monday through Sunday. The panel starts Monday 2011-07-04 and ends with the week of 2025-12-22: 756 weeks, 17 neighborhoods, and 3 categories (38,556 rows). The first four weeks are dropped because they do not have four weeks of history, leaving 38,352 supervised rows.

| Split | Target weeks | Role |
| --- | --- | --- |
| Train | 2011-08-01 through 2022-12-19 | Fit models |
| Validation | 2022-12-26 through 2024-12-23 | Choose the configuration |
| Test | 2024-12-30 through 2025-12-22 | Score once |

Neighborhood aliases are Allston and Brighton to Allston / Brighton, Mattapan to Greater Mattapan, and South Boston to South Boston / South Boston Waterfront. Pothole repair includes `Request for Pothole Repair`, `Pothole Repair (Internal)`, and `BWSC Pothole`. `Pothole Repair (Internal)` exists only in 2011–2016, so the category is not only resident reports.

Features for a target week are that neighborhood and category's counts from the previous one to four weeks, the mean of the previous two and previous four weeks, the change from two weeks ago to last week, and the month and ISO week of the target Monday. Negative forecasts are clipped to zero. The raw value is kept.

## Where the outputs are

- `reports/data_audit.json` records input hashes, rows removed at each cleaning step, and the 2023–2025 checks.
- `reports/metrics/test_metrics.csv` and `reports/metrics/test_comparison.csv` are the 2025 scores.
- `reports/metrics/eval_2026_metrics.csv` and `reports/metrics/eval_2026_volume_check.csv` are the early-2026 check.
- `reports/predictions/` holds the row-level forecasts. Test rows have actual counts. A next-week file is written only when the target week is entirely on the old system.
- `models/` holds the fitted models and `model_metadata.json`. These are generated and are not the source data.

Cleaning retains 563,786 requests: 176,446 pothole, 228,804 street cleaning, and 158,536 missed waste.

## Limitations

Reported requests are not the same as work completed, and they miss demand that was never called in. Street-cleaning volume is very low from July 2011 through early 2012. The pothole category mixes resident, employee, and utility reports, and that mix changes after 2016. Neighborhood shares drift, which is why a citywide forecast split by a 12-year share does worse than neighborhood history. The models underpredict street cleaning when a year is busier than the training period. Weather is not a feature. Recent counts already reflect recent weather, and an explicit weather variable could help the first week of a freeze or storm, mainly for potholes. That was left for later work.

The new 311 system uses different service names and timestamps. Its records are used only to find the switch date. They are not passed through the old-system model.

A dashboard and a live staffing recommendation were not built. The scores above are a historical comparison, not a claim that the city should staff from these numbers.
```