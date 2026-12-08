from math import ceil
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = PROJECT_ROOT / "reports"

# Select each method once. The adaptation report also contains
# logistic regression, which is already in the baseline report.
EXPERIMENTS = [
    ("baseline", ["dummy", "logistic", "random_forest"]),
    ("adaptation", ["coral_mean_logistic"]),
    ("tca", ["linear_tca_logistic"]),
    ("pca", ["pooled_pca_logistic"]),
]

result_tables = []
prediction_tables = []
expected_projects = {"ant", "camel", "ivy", "jedit"}

for prefix, models in EXPERIMENTS:
    results = pd.read_csv(REPORT_DIR / f"{prefix}_results.csv")
    predictions = pd.read_csv(REPORT_DIR / f"{prefix}_predictions.csv")

    results = results.loc[results["model"].isin(models)].copy()
    predictions = predictions.loc[
        predictions["model"].isin(models)
    ].copy()

    for model in models:
        model_results = results.loc[results["model"] == model]
        model_predictions = predictions.loc[predictions["model"] == model]

        if (
            len(model_results) != 4
            or set(model_results["test_project"]) != expected_projects
            or set(model_predictions["project"]) != expected_projects
        ):
            raise ValueError(f"Incomplete project results for {model}")

    result_tables.append(results)
    prediction_tables.append(predictions)

all_results = pd.concat(result_tables, ignore_index=True)
all_predictions = pd.concat(prediction_tables, ignore_index=True)

if all_results.duplicated(["test_project", "model"]).any():
    raise ValueError("Duplicate model/project results.")

identifier_columns = ["project", "version", "class_name"]
if all_predictions.duplicated(identifier_columns + ["model"]).any():
    raise ValueError("Duplicate prediction identifiers.")

# Every class must appear once per model, with the same true label.
coverage = all_predictions.groupby(identifier_columns).agg(
    model_count=("model", "nunique"),
    label_count=("defective", "nunique"),
)
if not coverage["model_count"].eq(6).all():
    raise ValueError("Models were evaluated on different class sets.")
if not coverage["label_count"].eq(1).all():
    raise ValueError("Defect labels differ between prediction files.")

ranking_rows = []

for (project, model), group in all_predictions.groupby(["project", "model"]):
    budget = ceil(0.20 * len(group))
    total_defective = int(group["defective"].sum())

    cutoff = (
        group["risk_score"]
        .sort_values(ascending=False)
        .iloc[budget - 1]
    )

    above = group.loc[group["risk_score"] > cutoff]
    tied = group.loc[group["risk_score"] == cutoff]
    slots = budget - len(above)

    expected_found = (
        above["defective"].sum() + slots * tied["defective"].mean()
    )

    recall = expected_found / total_defective
    random_recall = budget / len(group)

    ranking_rows.append({
        "test_project": project,
        "model": model,
        "inspect": budget,
        "expected_found": expected_found,
        "recall_at_20pct": recall,
        "precision_at_20pct": expected_found / budget,
        "lift_over_random": recall / random_recall,
    })

rankings = pd.DataFrame(ranking_rows)

comparison = all_results.merge(
    rankings,
    on=["test_project", "model"],
    validate="one_to_one",
)

comparison.to_csv(REPORT_DIR / "all_model_results.csv", index=False)
all_predictions.to_csv(
    REPORT_DIR / "all_model_predictions.csv", index=False
)

metrics = [
    "roc_auc", "average_precision", "f1",
    "recall_at_20pct", "lift_over_random",
]

# Give each project equal weight, regardless of its size.
macro_summary = comparison.groupby("model")[metrics].mean()
macro_summary.to_csv(REPORT_DIR / "model_macro_summary.csv")

print("=== TOP-20% RECALL BY PROJECT ===")
print(
    comparison.pivot(
        index="test_project",
        columns="model",
        values="recall_at_20pct",
    ).round(4).to_string()
)

print("\n=== MACRO AVERAGES: EACH PROJECT HAS EQUAL WEIGHT ===")
print(macro_summary.round(4).to_string())

print("\nSaved reports/all_model_results.csv")
print("Saved reports/all_model_predictions.csv")
print("Saved reports/model_macro_summary.csv")
