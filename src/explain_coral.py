from pathlib import Path
from domain_adaptation import coral_align
import numpy as np
import pandas as pd
import shap
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = PROJECT_ROOT / "reports"
OUTPUT_DIR = REPORT_DIR / "explanations"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "wmc", "dit", "noc", "cbo", "rfc",
    "lcom", "ca", "ce", "npm", "lcom3",
    "loc", "dam", "moa", "mfa", "cam",
    "ic", "cbm", "amc", "max_cc", "avg_cc",
]

df = pd.read_csv(
    PROJECT_ROOT / "data" / "processed" / "combined_defect_data.csv"
)
saved = pd.read_csv(REPORT_DIR / "adaptation_predictions.csv")

global_tables = []
summaries = []

for project in sorted(df["project"].unique()):
    source = df.loc[df["project"] != project].copy()
    target = df.loc[df["project"] == project].copy().reset_index(drop=True)

    scaler = StandardScaler()
    X_source = scaler.fit_transform(source[FEATURES])
    X_target = scaler.transform(target[FEATURES])

    # Reproduce the original CORAL training procedure.
    aligned_source = coral_align(
        X_source,
        X_target,
        ridge=1.0,
    )

    model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=5000)
    model.fit(aligned_source, source["defective"])

    scores = model.predict_proba(X_target)[:, 1]
    log_odds = model.decision_function(X_target)

    # Match each prediction to its previously saved class identifier.
    keys = ["project", "version", "class_name"]
    current = target[keys].copy()
    current["current_score"] = scores

    reference = saved.loc[
        (saved["project"] == project) & (
            saved["model"] == "coral_mean_logistic")
    ]

    matched = current.merge(
        reference[keys + ["risk_score"]],
        on=keys,
        how="left",
        validate="one_to_one",
    )

    if matched["risk_score"].isna().any() or not np.allclose(
        matched["current_score"], matched["risk_score"],
        rtol=1e-7, atol=1e-9,
    ):
        raise ValueError(f"{project}: baseline predictions changed.")

    masker = shap.maskers.Independent(
        X_source, max_samples=len(X_source)
    )
    explainer = shap.LinearExplainer(
        model, masker, feature_names=FEATURES
    )
    explanation = explainer(X_target)

    reconstructed = (
        explanation.base_values + explanation.values.sum(axis=1)
    )

    if not np.allclose(reconstructed, log_odds, rtol=1e-6, atol=1e-7):
        raise ValueError(f"{project}: SHAP additivity failed.")

    if not np.allclose(expit(reconstructed), scores, rtol=1e-6, atol=1e-7):
        raise ValueError(f"{project}: score reconstruction failed.")

    # Compare each target metric with its source training range.
    source_min = source[FEATURES].min()
    source_max = source[FEATURES].max()
    outside = (
        target[FEATURES].lt(source_min, axis="columns")
        | target[FEATURES].gt(source_max, axis="columns")
    )

    export = target[keys + ["defective"] + FEATURES].copy()
    export["model"] = "coral_mean_logistic"
    export["risk_score"] = scores
    export["prediction"] = (scores >= 0.5).astype(int)
    export["base_log_odds"] = explanation.base_values
    export["outside_range_count"] = outside.sum(axis=1)
    export["outside_range_features"] = outside.apply(
        lambda row: ", ".join(row.index[row]), axis=1
    )

    for index, feature in enumerate(FEATURES):
        export[f"shap_{feature}"] = explanation.values[:, index]

    export.to_csv(
        OUTPUT_DIR / f"{project}_coral_mean_logistic_explanations.csv", index=False
    )

    importance = pd.DataFrame({
        "project": project,
        "feature": FEATURES,
        "mean_absolute_shap": np.abs(explanation.values).mean(axis=0),
    })
    global_tables.append(importance)

    summaries.append({
        "project": project,
        "explained_classes": len(target),
        "classes_outside_source_ranges": int(outside.any(axis=1).sum()),
        "max_additivity_error": float(
            np.abs(reconstructed - log_odds).max()
        ),
    })

    print(f"PASS: {project} — predictions and explanations verified.")

pd.concat(global_tables, ignore_index=True).to_csv(
    OUTPUT_DIR / "coral_mean_logistic_global_importance_by_project.csv", index=False
)

summary = pd.DataFrame(summaries)
summary.to_csv(OUTPUT_DIR / "coral_explanation_checks.csv", index=False)

print("\n=== EXPLANATION SUMMARY ===")
print(summary.to_string(index=False))

print("\n=== TOP THREE FEATURES PER PROJECT ===")
importance = pd.concat(global_tables, ignore_index=True)
top_features = (
    importance.sort_values(
        ["project", "mean_absolute_shap"], ascending=[True, False]
    )
    .groupby("project")
    .head(3)
)
print(top_features.round(4).to_string(index=False))

print(f"\nExports saved to: {OUTPUT_DIR}")
