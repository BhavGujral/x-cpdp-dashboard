from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from scipy.special import expit
import shap
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

import matplotlib
matplotlib.use("Agg")


PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = PROJECT_ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "wmc", "dit", "noc", "cbo", "rfc",
    "lcom", "ca", "ce", "npm", "lcom3",
    "loc", "dam", "moa", "mfa", "cam",
    "ic", "cbm", "amc", "max_cc", "avg_cc",
]

TARGET_PROJECT = "ant"

df = pd.read_csv(
    PROJECT_ROOT / "data" / "processed" / "combined_defect_data.csv"
)
source = df.loc[df["project"] != TARGET_PROJECT].copy()
target = (
    df.loc[df["project"] == TARGET_PROJECT]
    .copy()
    .reset_index(drop=True)
)

scaler = StandardScaler()
source_scaled = scaler.fit_transform(source[FEATURES])
target_scaled = scaler.transform(target[FEATURES])

model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=5000)
model.fit(source_scaled, source["defective"])

scores = model.predict_proba(target_scaled)[:, 1]
log_odds = model.decision_function(target_scaled)

# Confirm that we are explaining the original baseline predictions.
saved = pd.read_csv(REPORT_DIR / "baseline_predictions.csv")
saved = saved.loc[
    (saved["project"] == TARGET_PROJECT)
    & (saved["model"] == "logistic")
]

keys = ["project", "version", "class_name"]
current = target[keys].copy()
current["current_score"] = scores

matched = current.merge(
    saved[keys + ["risk_score"]],
    on=keys,
    how="left",
    validate="one_to_one",
)

if matched["risk_score"].isna().any() or not np.allclose(
    matched["current_score"], matched["risk_score"],
    rtol=1e-7, atol=1e-9,
):
    raise ValueError("Predictions differ from the saved baseline.")

# Use ALL source rows as the background reference.
# Independent masking does not model correlations between features.
masker = shap.maskers.Independent(
    source_scaled,
    max_samples=len(source_scaled),
)
explainer = shap.LinearExplainer(
    model,
    masker,
    feature_names=FEATURES,
)
explanations = explainer(target_scaled)

# Verify explanations for every Ant class, not just the plotted one.
reconstructed_log_odds = (
    explanations.base_values + explanations.values.sum(axis=1)
)

if not np.allclose(
    reconstructed_log_odds, log_odds, rtol=1e-6, atol=1e-7
):
    raise ValueError("SHAP log-odds reconstruction failed.")

if not np.allclose(
    expit(reconstructed_log_odds), scores, rtol=1e-6, atol=1e-7
):
    raise ValueError("SHAP probability reconstruction failed.")

# Select by model score alone, without using the defect label.
chosen = int(np.argmax(scores))
class_name = target.loc[chosen, "class_name"]
base_value = float(np.asarray(explanations.base_values)[chosen])
contributions = explanations.values[chosen]

local_table = pd.DataFrame({
    "feature": FEATURES,
    "original_value": target.loc[chosen, FEATURES].to_numpy(dtype=float),
    "shap_log_odds": contributions,
})
local_table["absolute_contribution"] = np.abs(contributions)
local_table = local_table.sort_values(
    "absolute_contribution", ascending=False
)

local_table.to_csv(
    REPORT_DIR / "ant_logistic_local_shap.csv", index=False
)

# Scaling is one-to-one per metric, so we can display original units
# alongside the corresponding scaled-model SHAP contributions.
display_explanation = shap.Explanation(
    values=contributions,
    base_values=base_value,
    data=target.loc[chosen, FEATURES].to_numpy(dtype=float),
    feature_names=FEATURES,
)

shap.plots.waterfall(display_explanation, max_display=12, show=False)
plt.title("Ant: highest-scored class\nLogistic SHAP contributions (log-odds)")
plt.tight_layout()

figure_path = FIGURE_DIR / "ant_logistic_shap_waterfall.png"
plt.savefig(figure_path, dpi=180, bbox_inches="tight")
plt.close()

print("PASS: predictions match the saved baseline.")
print("PASS: SHAP contributions reconstruct all Ant log-odds.")
print("PASS: reconstructed scores match all Ant model scores.")

print("\n=== EXPLAINED CLASS ===")
print("Class:", class_name)
print(f"Model risk score: {scores[chosen]:.6f}")
print("Recorded defect label:", target.loc[chosen, "defective"])
print(f"Reference log-odds: {base_value:.6f}")
print(f"Sum of SHAP contributions: {contributions.sum():.6f}")
print(f"Final log-odds: {log_odds[chosen]:.6f}")

print("\n=== LARGEST CONTRIBUTIONS ===")
print(local_table.head(10).round(4).to_string(index=False))

print(f"\nChart saved to: {figure_path}")
print("Table saved to reports/ant_logistic_local_shap.csv")
# Global importance across all held-out Ant classes.
global_importance = pd.DataFrame({
    "feature": FEATURES,
    "mean_absolute_shap": np.abs(explanations.values).mean(axis=0),
}).sort_values("mean_absolute_shap", ascending=False)

global_importance.to_csv(
    REPORT_DIR / "ant_logistic_global_shap.csv", index=False
)

# A larger mean absolute contribution means more influence,
# but does not indicate whether the influence is positive or negative.
plot_data = global_importance.head(15).sort_values("mean_absolute_shap")

fig, ax = plt.subplots(figsize=(9, 7))
ax.barh(
    plot_data["feature"],
    plot_data["mean_absolute_shap"],
    color="#2563eb",
)
ax.set_xlabel("Mean absolute SHAP contribution (log-odds)")
ax.set_title("Logistic model: importance across all held-out Ant classes")
fig.tight_layout()

global_figure = FIGURE_DIR / "ant_logistic_global_importance.png"
fig.savefig(global_figure, dpi=180, bbox_inches="tight")
plt.close(fig)

# Inspect source ranges for the selected highest-scored class.
range_check = pd.DataFrame({
    "feature": FEATURES,
    "class_value": target.loc[chosen, FEATURES].to_numpy(dtype=float),
    "source_min": source[FEATURES].min().to_numpy(),
    "source_max": source[FEATURES].max().to_numpy(),
    "absolute_shap": np.abs(contributions),
})

range_check["outside_source_range"] = (
    (range_check["class_value"] < range_check["source_min"])
    | (range_check["class_value"] > range_check["source_max"])
)

range_check = range_check.sort_values("absolute_shap", ascending=False)
range_check.to_csv(
    REPORT_DIR / "ant_selected_class_range_check.csv", index=False
)

print("\n=== GLOBAL IMPORTANCE: ALL ANT CLASSES ===")
print(global_importance.head(10).round(4).to_string(index=False))

print("\n=== SELECTED CLASS: TRAINING RANGE CHECK ===")
print("Class:", class_name)
print(f"Model risk score: {scores[chosen]:.6f}")
print("Recorded defect label:", target.loc[chosen, "defective"])
print(range_check.head(10).round(4).to_string(index=False))

print(f"\nGlobal chart saved to: {global_figure}")
