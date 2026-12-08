from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

from domain_adaptation import coral_align

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "combined_defect_data.csv"
REPORT_DIR = PROJECT_ROOT / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "wmc", "dit", "noc", "cbo", "rfc",
    "lcom", "ca", "ce", "npm", "lcom3",
    "loc", "dam", "moa", "mfa", "cam",
    "ic", "cbm", "amc", "max_cc", "avg_cc",
]

df = pd.read_csv(DATA_PATH)
results = []
prediction_tables = []

for target_project in sorted(df["project"].unique()):
    source = df.loc[df["project"] != target_project].copy()
    target = df.loc[df["project"] == target_project].copy()

    X_source = source[FEATURES]
    y_source = source["defective"]
    X_target = target[FEATURES]

    # Learn scaling from source projects only.
    scaler = StandardScaler()
    source_scaled = scaler.fit_transform(X_source)
    target_scaled = scaler.transform(X_target)

    # Adaptation receives metrics only, never target labels.
    source_aligned = coral_align(
        source_scaled,
        target_scaled,
        ridge=1.0,
    )

    training_versions = {
        "logistic": source_scaled,
        "coral_mean_logistic": source_aligned,
    }

    for model_name, training_features in training_versions.items():
        print(f"Training {model_name}; test project = {target_project}")

        model = LogisticRegression(
            C=1.0,
            solver="lbfgs",
            max_iter=5000,
        )
        model.fit(training_features, y_source)

        # Source was moved into the target coordinate system.
        # Therefore, do NOT apply the CORAL source transform to target.
        positive_column = list(model.classes_).index(1)
        scores = model.predict_proba(target_scaled)[:, positive_column]
        predictions = (scores >= 0.5).astype(int)

        # Read target labels only for evaluation.
        y_target = target["defective"]

        tn, fp, fn, tp = confusion_matrix(
            y_target, predictions, labels=[0, 1]
        ).ravel()

        results.append({
            "test_project": target_project,
            "model": model_name,
            "accuracy": accuracy_score(y_target, predictions),
            "precision": precision_score(
                y_target, predictions, zero_division=0
            ),
            "recall": recall_score(
                y_target, predictions, zero_division=0
            ),
            "f1": f1_score(y_target, predictions, zero_division=0),
            "roc_auc": roc_auc_score(y_target, scores),
            "average_precision": average_precision_score(y_target, scores),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        })

        rows = target[
            ["project", "version", "class_name", "defective"]
        ].copy()
        rows["model"] = model_name
        rows["risk_score"] = scores
        rows["prediction"] = predictions
        prediction_tables.append(rows)

results_df = pd.DataFrame(results)

# Confirm the unadapted model reproduces our original baseline.
baseline = pd.read_csv(REPORT_DIR / "baseline_results.csv")
metric_columns = [
    "accuracy", "precision", "recall", "f1",
    "roc_auc", "average_precision",
]

old = (
    baseline.loc[baseline["model"] == "logistic"]
    .set_index("test_project")
    .sort_index()
)
new = (
    results_df.loc[results_df["model"] == "logistic"]
    .set_index("test_project")
    .sort_index()
)

if not old.index.equals(new.index):
    raise ValueError("Baseline and adaptation project sets differ.")

if not np.allclose(
    old[metric_columns].to_numpy(),
    new[metric_columns].to_numpy(),
    rtol=1e-7,
    atol=1e-9,
):
    raise ValueError("Unadapted results differ from the original baseline.")

results_df.to_csv(REPORT_DIR / "adaptation_results.csv", index=False)
pd.concat(prediction_tables, ignore_index=True).to_csv(
    REPORT_DIR / "adaptation_predictions.csv", index=False
)

print("\nPASS: unadapted logistic reproduces the original baseline.")

print("\n=== ADAPTATION RESULTS ===")
print(results_df.round(4).to_string(index=False))

comparison = results_df.pivot(
    index="test_project",
    columns="model",
    values=["roc_auc", "average_precision", "f1"],
)

deltas = pd.DataFrame({
    metric: (
        comparison[(metric, "coral_mean_logistic")]
        - comparison[(metric, "logistic")]
    )
    for metric in ["roc_auc", "average_precision", "f1"]
})

print("\n=== CHANGE AFTER ADAPTATION ===")
print("Positive = improvement; negative = deterioration.")
print(deltas.round(4).to_string())

print("\nSaved reports/adaptation_results.csv")
print("Saved reports/adaptation_predictions.csv")
