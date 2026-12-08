from pathlib import Path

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

import numpy as np
from sklearn.decomposition import PCA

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

MODEL_NAME = "pooled_pca_logistic"
df = pd.read_csv(DATA_PATH)
results = []
prediction_tables = []

for target_project in sorted(df["project"].unique()):
    print(f"Training {MODEL_NAME}; test project = {target_project}")

    source = df.loc[df["project"] != target_project].copy()
    target = df.loc[df["project"] == target_project].copy()

    X_source = source[FEATURES]
    y_source = source["defective"]
    X_target = target[FEATURES]

    # Initial scaling: fit on source only.
    metric_scaler = StandardScaler()
    source_scaled = metric_scaler.fit_transform(X_source)
    target_scaled = metric_scaler.transform(X_target)

    # Transductive PCA control: same unlabeled data access as TCA.
    # No target labels and no explicit domain-alignment objective.
    adapter = PCA(
        n_components=10,
        svd_solver="full",
    )
    pooled_features = np.vstack([source_scaled, target_scaled])
    adapter.fit(pooled_features)

    source_components = adapter.transform(source_scaled)
    target_components = adapter.transform(target_scaled)

    # Scale components using source statistics only.
    component_scaler = StandardScaler()
    source_ready = component_scaler.fit_transform(source_components)
    target_ready = component_scaler.transform(target_components)

    model = LogisticRegression(
        C=1.0,
        solver="lbfgs",
        max_iter=5000,
    )
    model.fit(source_ready, y_source)

    positive_column = list(model.classes_).index(1)
    scores = model.predict_proba(target_ready)[:, positive_column]
    predictions = (scores >= 0.5).astype(int)

    # Target labels enter only here, for evaluation.
    y_target = target["defective"]

    tn, fp, fn, tp = confusion_matrix(
        y_target, predictions, labels=[0, 1]
    ).ravel()

    results.append({
        "test_project": target_project,
        "model": MODEL_NAME,
        "accuracy": accuracy_score(y_target, predictions),
        "precision": precision_score(
            y_target, predictions, zero_division=0
        ),
        "recall": recall_score(y_target, predictions, zero_division=0),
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
    rows["model"] = MODEL_NAME
    rows["risk_score"] = scores
    rows["prediction"] = predictions
    prediction_tables.append(rows)

results_df = pd.DataFrame(results)
results_df.to_csv(REPORT_DIR / "pca_results.csv", index=False)

pd.concat(prediction_tables, ignore_index=True).to_csv(
    REPORT_DIR / "pca_predictions.csv", index=False
)

print("\n=== POOLED PCA CONTROL RESULTS ===")
print(results_df.round(4).to_string(index=False))

# Compare with the saved unadapted logistic baseline.
baseline = pd.read_csv(REPORT_DIR / "baseline_results.csv")
baseline = (
    baseline.loc[baseline["model"] == "logistic"]
    .set_index("test_project")
    .sort_index()
)
adapted = results_df.set_index("test_project").sort_index()

if not baseline.index.equals(adapted.index):
    raise ValueError("Baseline and PCA project sets differ.")

metrics = ["roc_auc", "average_precision", "f1"]
changes = adapted[metrics] - baseline[metrics]

print("\n=== CHANGE VS UNADAPTED LOGISTIC ===")
print("Positive = improvement; negative = deterioration.")
print(changes.round(4).to_string())

print("\nSaved reports/pca_results.csv")
print("Saved reports/pca_predictions.csv")
