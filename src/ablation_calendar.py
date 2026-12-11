# Ablation: how much do the calendar features help Approach A?
#
# Retrains each selected Approach A configuration (same settings as model_metadata.json)
# twice, with and without the calendar features (month and week-of-year sine/cosine), and
# scores both versions:
#   validation  fit on train, score 2023-2024
#   test        fit on train + validation, score 2025 (a post-hoc analysis; nothing is
#               selected or changed based on it)
#
# Reads   data/processed/features.csv, models/model_metadata.json
# Writes  reports/metrics/ablation_calendar.csv
#         reports/figures/ablation_calendar.png
#
# Run from the repository root:  python -m src.ablation_calendar

from __future__ import annotations

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from . import baselines as BL
from . import build_features as B
from . import constants as C
from . import train as T
from .metrics import score

FIGURES_DIR = C.REPORTS_DIR / "figures"
ABLATION_METRICS_PATH = C.METRICS_DIR / "ablation_calendar.csv"
ABLATION_FIGURE_PATH = FIGURES_DIR / "ablation_calendar.png"

FEATURE_SETS = {
    "with calendar": B.FEATURE_COLUMNS,
    "without calendar": [c for c in B.FEATURE_COLUMNS if c not in B.CALENDAR_COLUMNS],
}
FAMILY_LABELS = {
    "linear_regression": "Linear regression",
    "random_forest": "Random forest",
    "gradient_boosting": "Gradient boosting",
}
CATEGORY_LABELS = {
    "pothole_repair": "Potholes",
    "street_cleaning": "Street cleaning",
    "missed_waste_collection": "Missed trash",
}


def make_pipeline(family: str, params: dict, numeric: list[str]) -> Pipeline:
    # Same as src.train.make_pipeline, with the numeric feature list as a parameter.
    encoder = OneHotEncoder(
        categories=[C.NEIGHBORHOODS, B.CATEGORY_KEYS],
        drop="first" if family == "linear_regression" else None,
        handle_unknown="error",
        sparse_output=False,
    )
    preprocessing = ColumnTransformer(
        [("categorical", encoder, B.GROUP_COLUMNS), ("numeric", "passthrough", numeric)],
        remainder="drop",
    )
    return Pipeline([("preprocess", preprocessing), ("model", T.make_estimator(family, params))])


def run(features: pd.DataFrame, selected: dict) -> pd.DataFrame:
    splits = {
        "validation": (features[features["split"] == "train"], features[features["split"] == "validation"]),
        "test": (T.final_fit_rows(features), features[features["split"] == "test"]),
    }
    frames = []
    for split, (fit_rows, score_rows) in splits.items():
        for family, info in selected.items():
            for feature_set, numeric in FEATURE_SETS.items():
                pipeline = make_pipeline(family, info["params"], numeric)
                pipeline.fit(fit_rows[B.GROUP_COLUMNS + numeric], fit_rows["target"])
                raw = pipeline.predict(score_rows[B.GROUP_COLUMNS + numeric])
                frame = T.prediction_frame(score_rows, f"{family} | {feature_set}", family, raw)
                frame["feature_set"] = feature_set
                frame["eval_split"] = split
                frames.append(frame)
                print(f"  {split:<10} {family:<18} {feature_set:<17} done")
    return pd.concat(frames, ignore_index=True)


def summarize(predictions: pd.DataFrame) -> pd.DataFrame:
    overall = score(predictions, ["eval_split", "model", "feature_set"]).assign(category="all")
    by_category = score(predictions, ["eval_split", "model", "feature_set", "category"])
    table = pd.concat([overall, by_category], ignore_index=True)
    return table[["eval_split", "model", "feature_set", "category", "n_rows", "mae", "rmse", "mean_signed_error"]]


def plot(table: pd.DataFrame) -> None:
    # One chart, one question: how much better than the four-week average is the random
    # forest, with and without the calendar features? Bars are % improvement in MAE over
    # that baseline on the 2025 test year; right of zero is better.
    test = table[(table["eval_split"] == "test") & (table["model"] == "random_forest")]
    baseline_overall = pd.read_csv(C.TEST_METRICS_PATH).set_index("run_id")["mae"]["baseline_four_week_mean"]
    by_cat = pd.read_csv(C.TEST_METRICS_BY_CATEGORY_PATH)
    baseline = by_cat[by_cat["run_id"] == "baseline_four_week_mean"].set_index("category")["mae"].to_dict()
    baseline["all"] = baseline_overall

    groups = ["all"] + list(CATEGORY_LABELS)
    labels = {"all": "All services", **CATEGORY_LABELS}
    styles = {"with calendar": ("#2a6fdb", "With calendar features"), "without calendar": ("#a8a8a8", "Without calendar features")}

    fig, ax = plt.subplots(figsize=(9, 4.6))
    height = 0.36
    ys = list(range(len(groups)))[::-1]
    for i, (feature_set, (color, legend)) in enumerate(styles.items()):
        gains = []
        for group in groups:
            mae = test[(test["category"] == group) & (test["feature_set"] == feature_set)]["mae"].iloc[0]
            gains.append((baseline[group] - mae) / baseline[group] * 100)
        offsets = [y + (0.5 - i) * height for y in ys]
        ax.barh(offsets, gains, height=height, color=color, label=legend)
        for y, gain in zip(offsets, gains):
            ax.annotate(f"{gain:+.1f}%", (gain, y), xytext=(5 if gain >= 0 else -5, 0), textcoords="offset points",
                        ha="left" if gain >= 0 else "right", va="center", fontsize=9)

    ax.axvline(0, color="#333333", linewidth=1)
    ax.set_yticks(ys, [labels[g] for g in groups])
    ax.tick_params(axis="y", length=0, labelsize=10)
    ax.spines[["top", "right", "left"]].set_visible(False)
    low, high = ax.get_xlim()
    ax.set_xlim(low - 1, high + 1)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:+.0f}%" if v else "0%")
    ax.set_xlabel("Random forest's error compared with the four-week average, 2025 test year", fontsize=9, labelpad=18)
    # The zero line is the baseline itself, so it is named on the chart.
    ax.text(0, len(groups) - 0.42, "Four-week average\n(0% = same error)", ha="center", va="bottom",
            fontsize=9, fontweight="bold", color="#333333")
    ax.text(0.98, -0.12, "better than the four-week average \u2192", transform=ax.transAxes, ha="right", fontsize=8, color="#555555")
    ax.text(0.02, -0.12, "\u2190 worse than the four-week average", transform=ax.transAxes, ha="left", fontsize=8, color="#555555")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("Calendar features give the random forest its edge over a four-week average",
                 fontsize=11, loc="left", pad=34)
    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(ABLATION_FIGURE_PATH, dpi=200)


def main() -> int:
    try:
        features = BL.load_features()
        metadata = json.loads(C.MODEL_METADATA_PATH.read_text())
        selected = metadata["approach_a"]["selected"]
    except (FileNotFoundError, KeyError, ValueError) as error:
        print(f"ERROR: {error}. Run the pipeline through src.train first.", file=sys.stderr)
        return 1

    print("Fitting each selected Approach A configuration with and without calendar features ...")
    predictions = run(features, selected)
    table = summarize(predictions)
    BL.write_csv(table, ABLATION_METRICS_PATH)
    plot(table)

    overall = table[table["category"] == "all"]
    wide = overall.pivot_table(index=["eval_split", "model"], columns="feature_set", values="mae")
    wide["change_without_pct"] = (wide["without calendar"] / wide["with calendar"] - 1) * 100
    print("\nMAE with and without calendar features (positive change = worse without):")
    print(wide.round(3).to_string())
    by_cat = table[(table["model"] == "random_forest") & (table["category"] != "all")]
    print("\nRandom forest by service:")
    print(by_cat.pivot_table(index=["eval_split", "category"], columns="feature_set", values="mae").round(3).to_string())
    print(f"\nWrote {ABLATION_METRICS_PATH.relative_to(C.REPO_ROOT)} and {ABLATION_FIGURE_PATH.relative_to(C.REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())