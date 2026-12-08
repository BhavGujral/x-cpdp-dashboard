from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"

DATASETS = {
    "ant-1.7.csv": "ant",
    "camel-1.6.csv": "camel",
    "ivy-2.0.csv": "ivy",
    "jedit-4.2.csv": "jEdit",
}

FEATURES = [
    "wmc", "dit", "noc", "cbo", "rfc",
    "lcom", "ca", "ce", "npm", "lcom3",
    "loc", "dam", "moa", "mfa", "cam",
    "ic", "cbm", "amc", "max_cc", "avg_cc",
]

EXPECTED_COLUMNS = {"project", "version", "class_name", "bug", *FEATURES}
summary = []

for filename, expected_project in DATASETS.items():
    print(f"\n=== {filename} ===")

    path = RAW_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path)
    df = df.rename(columns={"name": "project", "name.1": "class_name"})

    missing_columns = EXPECTED_COLUMNS - set(df.columns)
    extra_columns = set(df.columns) - EXPECTED_COLUMNS

    if missing_columns or extra_columns:
        raise ValueError(
            f"{filename}: missing columns={sorted(missing_columns)}, "
            f"unexpected columns={sorted(extra_columns)}"
        )

    if df.empty:
        raise ValueError(f"{filename}: dataset is empty.")

    if not df["project"].eq(expected_project).all():
        raise ValueError(f"{filename}: unexpected project identifiers.")

    # Reject text where we expect numbers.
    numeric = df[FEATURES + ["bug"]].apply(pd.to_numeric, errors="raise")
    bugs = numeric["bug"]

    if not np.isfinite(bugs.to_numpy(dtype=float)).all():
        raise ValueError(f"{filename}: missing or infinite bug counts.")

    if (bugs < 0).any() or (bugs % 1 != 0).any():
        raise ValueError(f"{filename}: invalid bug counts.")

    metrics = numeric[FEATURES]
    defective = bugs > 0

    print("Column check: PASS")
    print("Versions found:", df["version"].unique().tolist())

    summary.append({
        "dataset": filename,
        "rows": len(df),
        "defective": int(defective.sum()),
        "defective_%": round(100 * defective.mean(), 2),
        "missing_cells": int(df.isna().sum().sum()),
        "infinite_metrics": int(
            np.isinf(metrics.to_numpy(dtype=float)).sum()
        ),
        "negative_metrics": int((metrics < 0).sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_ids": int(
            df.duplicated(["project", "version", "class_name"]).sum()
        ),
        "repeated_metric_rows": int(metrics.duplicated().sum()),
    })

print("\n=== COMBINED INSPECTION SUMMARY ===")
print(pd.DataFrame(summary).to_string(index=False))
print("\nInspection finished. Original CSV files were not modified.")
