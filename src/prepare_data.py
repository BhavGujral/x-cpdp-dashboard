from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

DATASETS = {
    "ant-1.7.csv": ("ant", "1.7"),
    "camel-1.6.csv": ("camel", "1.6"),
    "ivy-2.0.csv": ("ivy", "2.0"),
    "jedit-4.2.csv": ("jedit", "4.2"),
}

FEATURES = [
    "wmc", "dit", "noc", "cbo", "rfc",
    "lcom", "ca", "ce", "npm", "lcom3",
    "loc", "dam", "moa", "mfa", "cam",
    "ic", "cbm", "amc", "max_cc", "avg_cc",
]

tables = []

for filename, (project, version) in DATASETS.items():
    df = pd.read_csv(RAW_DIR / filename, dtype={"version": str})
    df = df.rename(columns={"name": "project", "name.1": "class_name"})

    # Standardize spelling and check the source identifiers.
    df["project"] = df["project"].str.strip().str.lower()

    if not df["project"].eq(project).all():
        raise ValueError(f"Unexpected project identifier in {filename}")

    observed_versions = pd.to_numeric(df["version"], errors="raise")
    if not observed_versions.eq(float(version)).all():
        raise ValueError(f"Unexpected version in {filename}")

    # Use a consistent version string, including "2.0" for Ivy.
    df["version"] = version

    numeric = df[FEATURES + ["bug"]].apply(pd.to_numeric, errors="raise")
    df[FEATURES + ["bug"]] = numeric

    # The target label: at least one recorded defect.
    df["defective"] = (df["bug"] > 0).astype(int)

    # Keep the original filename so every row can be traced.
    df["source_file"] = filename

    columns = (
        ["project", "version", "class_name", "source_file"]
        + FEATURES
        + ["bug", "defective"]
    )
    tables.append(df[columns])

combined = pd.concat(tables, ignore_index=True)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
output_path = OUTPUT_DIR / "combined_defect_data.csv"
combined.to_csv(output_path, index=False)

print("=== PREPARED DATASET ===")
print(f"Total rows: {len(combined)}")
print(f"Software metrics: {len(FEATURES)}")
print(f"Defective classes: {combined['defective'].sum()}")

print("\n=== PROJECT SUMMARY ===")
summary = combined.groupby("project").agg(
    classes=("defective", "size"),
    defective_classes=("defective", "sum"),
)
print(summary.to_string())

print(f"\nSaved to: {output_path}")
print("Original datasets were not modified.")
