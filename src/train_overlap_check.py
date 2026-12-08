from pathlib import Path
from sklearn.ensemble import RandomForestClassifier

import pandas as pd
from sklearn.dummy import DummyClassifier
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
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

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
    train = df.loc[df["project"] != target_project].copy()
    test = df.loc[df["project"] == target_project].copy()
    # Remove source rows whose metrics exactly match any target row.
    # Target defect labels are NOT used for this filtering.
    target_patterns = set(
        test[FEATURES].itertuples(index=False, name=None)
    )

    source_matches = [
        row in target_patterns
        for row in train[FEATURES].itertuples(index=False, name=None)
    ]

    original_train_rows = len(train)
    train = train.loc[
        [not matches for matches in source_matches]
    ].copy()

    removed = original_train_rows - len(train)

    print(
        f"\nTarget: {target_project} | "
        f"Training rows removed: {removed} | "
        f"Training rows remaining: {len(train)} | "
        f"Test rows unchanged: {len(test)}"
    )

    if set(train["defective"]) != {0, 1}:
        raise ValueError("Filtered training data must contain both labels.")

    X_train = train[FEATURES]
    y_train = train["defective"]
    X_test = test[FEATURES]
    y_test = test["defective"]

    # Create fresh models for each held-out project.
    models = {
        "dummy": DummyClassifier(strategy="prior"),
        "logistic": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=1.0,
                solver="lbfgs",
                max_iter=5000,
            ),
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            max_features="sqrt",
            random_state=42,
            n_jobs=-1,
        ),
    }

    for model_name, model in models.items():
        print(f"Training {model_name}; test project = {target_project}")

        model.fit(X_train, y_train)

        positive_column = list(model.classes_).index(1)
        scores = model.predict_proba(X_test)[:, positive_column]
        predictions = (scores >= 0.5).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_test, predictions, labels=[0, 1]
        ).ravel()

        results.append({
            "test_project": target_project,
            "model": model_name,
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "recall": recall_score(y_test, predictions, zero_division=0),
            "f1": f1_score(y_test, predictions, zero_division=0),
            "roc_auc": roc_auc_score(y_test, scores),
            "average_precision": average_precision_score(y_test, scores),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        })

        rows = test[
            ["project", "version", "class_name", "defective"]
        ].copy()
        rows["model"] = model_name
        rows["risk_score"] = scores
        rows["prediction"] = predictions
        prediction_tables.append(rows)

results_df = pd.DataFrame(results)
results_df.to_csv(REPORT_DIR / "overlap_results.csv", index=False)

pd.concat(prediction_tables, ignore_index=True).to_csv(
    REPORT_DIR / "overlap_predictions.csv", index=False
)

print("\n=== CROSS-PROJECT BASELINE RESULTS ===")
print(results_df.round(4).to_string(index=False))

print("\nSaved reports/overlap_results.csv")
print("Saved reports/overlap_predictions.csv")
