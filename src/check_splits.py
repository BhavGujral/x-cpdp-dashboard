from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "combined_defect_data.csv"

FEATURES = [
    "wmc", "dit", "noc", "cbo", "rfc",
    "lcom", "ca", "ce", "npm", "lcom3",
    "loc", "dam", "moa", "mfa", "cam",
    "ic", "cbm", "amc", "max_cc", "avg_cc",
]

df = pd.read_csv(DATA_PATH)
projects = sorted(df["project"].unique())

if len(projects) != 4:
    raise ValueError(f"Expected four projects, found: {projects}")

summary = []

for target_project in projects:
    train = df.loc[df["project"] != target_project].copy()
    test = df.loc[df["project"] == target_project].copy()

    # Confirm that the target project never appears in training.
    train_projects = set(train["project"])
    test_projects = set(test["project"])
    assert train_projects.isdisjoint(test_projects)

    # Both labels are needed for our planned evaluation metrics.
    if set(train["defective"]) != {0, 1}:
        raise ValueError("Training data must contain both labels.")
    if set(test["defective"]) != {0, 1}:
        raise ValueError("Test data must contain both labels.")

    # Count test classes whose names also occur in training.
    shared_name_mask = test["class_name"].isin(train["class_name"])

    # Compare only the 20 input metrics, excluding labels and identifiers.
    train_metric_patterns = set(
        train[FEATURES].itertuples(index=False, name=None)
    )
    matching_metric_mask = [
        row in train_metric_patterns
        for row in test[FEATURES].itertuples(index=False, name=None)
    ]

    summary.append({
        "test_project": target_project,
        "train_rows": len(train),
        "test_rows": len(test),
        "train_defective": int(train["defective"].sum()),
        "test_defective": int(test["defective"].sum()),
        "test_shared_names": int(shared_name_mask.sum()),
        "test_matching_metrics": sum(matching_metric_mask),
    })

    print(f"\n=== TEST PROJECT: {target_project} ===")
    print("Training projects:", ", ".join(sorted(train_projects)))

    if shared_name_mask.any():
        print("Examples of shared class names:")
        for name in test.loc[shared_name_mask, "class_name"].head(5):
            print(" -", name)
    else:
        print("No shared class names.")

print("\n=== SPLIT AND OVERLAP SUMMARY ===")
print(pd.DataFrame(summary).to_string(index=False))
print("\nChecks finished. No rows removed and no models trained.")
