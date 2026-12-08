from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = PROJECT_ROOT / "reports"
df = pd.read_csv(REPORT_DIR / "adaptation_predictions.csv")

required = {"project", "model", "class_name", "defective", "risk_score"}
if not required.issubset(df.columns):
    raise ValueError("Prediction file is missing required columns.")

if df.duplicated(["project", "model", "version", "class_name"]).any():
    raise ValueError("Duplicate prediction identifiers found.")

if not df["defective"].isin([0, 1]).all():
    raise ValueError("Invalid defect labels.")

scores = df["risk_score"]
if not np.isfinite(scores).all() or not scores.between(0, 1).all():
    raise ValueError("Invalid risk scores.")

results = []

for (project, model), group in df.groupby(["project", "model"]):
    total = len(group)
    total_defective = int(group["defective"].sum())

    if total_defective == 0:
        raise ValueError(f"No defective classes in {project}.")

    # Round up because we must inspect a whole number of classes.
    budget = ceil(0.20 * total)

    # Find the risk score at the inspection boundary.
    ordered_scores = group["risk_score"].sort_values(ascending=False)
    cutoff = ordered_scores.iloc[budget - 1]

    above = group.loc[group["risk_score"] > cutoff]
    tied = group.loc[group["risk_score"] == cutoff]
    remaining_slots = budget - len(above)

    # If scores tie, average over random selection within the tie.
    # Labels are used only to evaluate, never to decide the ordering.
    expected_found = (
        above["defective"].sum()
        + remaining_slots * tied["defective"].mean()
    )

    recall = expected_found / total_defective
    precision = expected_found / budget
    random_recall = budget / total

    results.append({
        "project": project,
        "model": model,
        "classes": total,
        "inspect": budget,
        "expected_found": expected_found,
        "total_defective": total_defective,
        "recall_at_20pct": recall,
        "precision_at_20pct": precision,
        "random_expected_recall": random_recall,
        "lift_over_random": recall / random_recall,
        "boundary_tie_size": len(tied),
    })

results_df = pd.DataFrame(results)
output_path = REPORT_DIR / "adaptation_ranking_results.csv"
results_df.to_csv(output_path, index=False)

print("=== TOP-20% CLASS INSPECTION RESULTS ===")
print(results_df.round(4).to_string(index=False))
print(f"\nSaved to: {output_path}")
print("Fractional counts represent expectations when risk scores tie.")
