
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from reliability_core import FEATURES, METHODS, FrozenPipeline


DATA_PATH = PROJECT_ROOT / "data" / "processed" / "combined_defect_data.csv"

METHOD_LABELS = {
    "logistic": "Logistic Regression",
    "coral_mean_logistic": "CORAL",
    "linear_tca_logistic": "Linear TCA",
}


def run_project_inference(
    target_metrics: pd.DataFrame,
    source_data_path: str | Path = DATA_PATH,
):
    """
    Fit fresh cross-project models and rank classes in an uploaded project.

    Target defect labels are neither required nor used.
    Target metrics are assumed to be extracted estimates.
    """

    if not isinstance(target_metrics, pd.DataFrame):
        raise TypeError("Target metrics must be a pandas DataFrame.")

    missing = [column for column in FEATURES if column not in target_metrics.columns]
    if missing:
        raise ValueError(f"Missing required metrics: {missing}")

    if len(target_metrics) < 2:
        raise ValueError(
            "At least two Java classes are required for domain adaptation."
        )

    target = target_metrics.copy()
    X_target = target[FEATURES].apply(pd.to_numeric, errors="coerce")

    if X_target.isna().any().any():
        bad_columns = X_target.columns[X_target.isna().any()].tolist()
        raise ValueError(f"Invalid or missing metric values: {bad_columns}")

    X_target_array = X_target.to_numpy(dtype=float)

    if not np.isfinite(X_target_array).all():
        raise ValueError("Target metrics contain non-finite values.")

    source_path = Path(source_data_path)
    if not source_path.exists():
        raise FileNotFoundError(
            f"Benchmark dataset not found: {source_path}"
        )

    source_df = pd.read_csv(source_path)

    required_source = FEATURES + ["defective", "project"]
    missing_source = [
        column for column in required_source
        if column not in source_df.columns
    ]
    if missing_source:
        raise ValueError(
            f"Benchmark dataset is missing columns: {missing_source}"
        )

    source_df = source_df.dropna(subset=required_source).copy()

    X_source = source_df[FEATURES].apply(
        pd.to_numeric, errors="coerce"
    )
    y_source = pd.to_numeric(
        source_df["defective"], errors="coerce"
    )

    valid_rows = (
        X_source.notna().all(axis=1)
        & y_source.notna()
    )

    X_source = X_source.loc[valid_rows]
    y_source = y_source.loc[valid_rows].astype(int)

    if not set(y_source.unique()).issuperset({0, 1}):
        raise ValueError(
            "Benchmark source data must contain both defect classes."
        )

    X_source_array = X_source.to_numpy(dtype=float)

    if not np.isfinite(X_source_array).all():
        raise ValueError("Benchmark source data contains non-finite values.")

    results = []
    fitted_models = {}

    for method in METHODS:
        print(f"Fitting {METHOD_LABELS.get(method, method)}...")

        model = FrozenPipeline().fit(
            X_source_array,
            y_source.to_numpy(),
            X_target_array,
            method,
        )

        risk_scores = np.asarray(model.scores(X_target_array)).reshape(-1)

        shap_values, base_values = model.explain(
            X_target_array,
            X_source_array,
        )

        shap_values = np.asarray(shap_values)
        if shap_values.shape != X_target_array.shape:
            raise ValueError(
                f"Unexpected explanation dimensions for {method}."
            )

        if not np.isfinite(risk_scores).all() or not np.isfinite(shap_values).all():
            raise ValueError(
                f"Model {method} generated invalid prediction values."
            )

        for index, (_, row) in enumerate(target.iterrows()):
            contributions = shap_values[index]

            strongest = np.argsort(
                np.abs(contributions)
            )[::-1][:3]

            output = {
                "class_name": row.get("class_name", f"Class_{index + 1}"),
                "source_file": row.get("source_file", ""),
                "model": method,
                "model_name": METHOD_LABELS.get(method, method),
                "risk_score": float(risk_scores[index]),
                "predicted_class": int(risk_scores[index] >= 0.5),
                "base_log_odds": (
                    float(np.asarray(base_values).reshape(-1)[index])
                    if np.asarray(base_values).size > 1
                    else float(np.asarray(base_values).reshape(-1)[0])
                ),
                "outside_source_range": bool(
                    np.any(
                        (X_target_array[index] < model.source_min)
                        | (X_target_array[index] > model.source_max)
                    )
                ),
                "top_3_metrics": ", ".join(
                    FEATURES[position] for position in strongest
                ),
            }

            for position, feature in enumerate(FEATURES):
                output[f"shap_{feature}"] = float(
                    contributions[position]
                )

            results.append(output)

        fitted_models[method] = model

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        ["model", "risk_score"],
        ascending=[True, False],
    ).reset_index(drop=True)

    summary = {
        "classes_analyzed": len(target),
        "source_classes": len(X_source_array),
        "source_projects": sorted(
            source_df.loc[valid_rows, "project"].unique().tolist()
        ),
        "methods": list(METHODS),
        "metric_status": "Estimated Java metrics; not benchmark-equivalent",
        "warning": (
            "Risk scores are model outputs, not calibrated defect probabilities. "
            "Uploaded-project metrics are heuristic estimates."
        ),
    }

    return results_df, summary, fitted_models

