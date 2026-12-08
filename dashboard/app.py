"""X-CPDP: Cross-Project Software Defect Prediction Dashboard."""

from pathlib import Path
import sys
import tempfile
import hashlib

import streamlit as st
import altair as alt
import pandas as pd


# ============================================================
# PROJECT PATHS - MUST COME BEFORE PROJECT IMPORTS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = ROOT / "src"

if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))


# ============================================================
# PROJECT MODULE IMPORTS
# ============================================================

from java_metric_extractor import extract_java_project
from project_inference import run_project_inference
# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="X-CPDP | Defect Prediction",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# CONSTANTS
# ============================================================

METHODS = {
    "logistic": "No adaptation",
    "coral_mean_logistic": "CORAL + mean",
    "linear_tca_logistic": "Linear TCA",
}

UPLOAD_METHODS = {
    "Logistic Regression": "logistic",
    "CORAL": "coral_mean_logistic",
    "Linear TCA": "linear_tca_logistic",
}

PROJECTS = {
    "ant": "Ant 1.7",
    "camel": "Camel 1.6",
    "ivy": "Ivy 2.0",
    "jedit": "jEdit 4.2",
}


# ============================================================
# CUSTOM STYLING
# ============================================================

st.markdown(
    """
    <style>
    .stApp {
        background: var(--background-color);
        color: var(--text-color);
    }

    .block-container {
        padding-top: 1.5rem;
        max-width: 1450px;
        padding-bottom: 3rem;
    }

    [data-testid="stMetric"] {
        background: var(--secondary-background-color);
        border: 1px solid color-mix(
            in srgb, var(--text-color) 15%, transparent
        );
        border-radius: 14px;
        padding: 16px;
    }

    [data-testid="stMetricLabel"] {
        color: var(--text-color);
    }

    h1, h2, h3 {
        letter-spacing: -0.025em;
    }

    .hero {
        background: linear-gradient(120deg, #152b4c, #234a70);
        border-radius: 18px;
        padding: 28px 32px;
        color: #ffffff;
        margin-bottom: 22px;
    }

    .hero h1 {
        color: #ffffff;
        margin: 5px 0 10px;
        font-size: 34px;
    }

    .hero p {
        color: #c9d8eb;
        margin: 0;
        font-size: 15px;
    }

    .eyebrow {
        color: #85d8d0;
        font-size: 12px;
        letter-spacing: 2px;
        font-weight: 700;
    }

    .section-note {
        color: var(--text-color);
        font-size: 13px;
    }

    [data-testid="stSidebar"] {
        background: var(--secondary-background-color);
    }

    [data-testid="stTabs"] button {
        color: var(--text-color);
        font-weight: 600;
    }

    [data-testid="stTabs"] button[aria-selected="true"] {
        color: var(--primary-color);
    }

    [data-testid="stTextInput"] input,
    [data-testid="stSelectbox"] div[data-baseweb="select"] > div {
        background: var(--secondary-background-color);
        color: var(--text-color);
    }

    [data-testid="stDataFrame"],
    [data-testid="stTable"] {
        color: var(--text-color);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# HEADER
# ============================================================

st.markdown(
    """
    <div class="hero">
        <span class="eyebrow">X-CPDP | RESEARCH DASHBOARD</span>
        <h1>Where should we inspect first?</h1>
        <p>
            Explainable cross-project software defect prediction.
            Analyze new Java projects and explore benchmark experiments.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# SIDEBAR
# ============================================================

reports_folder = ROOT / "reports" / "reliability"

runs = {
    path.name: path
    for path in reports_folder.glob("*")
    if path.is_dir()
    and (path / "outer_results.csv").exists()
    and (path / "instance_results.csv").exists()
}

run = None

with st.sidebar:
    st.title("X-CPDP")
    st.caption("Software quality research")
    st.divider()

    if runs:
        options = sorted(
            runs,
            key=lambda name: (
                name != "laptop-full",
                name != "full",
                name,
            ),
        )

        run = st.selectbox(
            "Research experiment",
            options,
            key="research_run_selector",
        )

    st.divider()
    st.caption("Explainable Cross-Project Defect Prediction")
    st.caption("20 structural metrics | 3 prediction methods")


# ============================================================
# LOAD AND VALIDATE RESEARCH RESULTS
# ============================================================

@st.cache_data
def load_results(path, outer_stamp, instance_stamp):
    folder = Path(path)

    outer = pd.read_csv(folder / "outer_results.csv")
    instances = pd.read_csv(folder / "instance_results.csv")

    return outer, instances


research_ready = False
results = pd.DataFrame()
instances = pd.DataFrame()
research_error = None

if run is not None:
    folder = runs[run]

    try:
        results, instances = load_results(
            str(folder),
            (folder / "outer_results.csv").stat().st_mtime_ns,
            (folder / "instance_results.csv").stat().st_mtime_ns,
        )

        required_result_columns = {
            "project",
            "method",
            "average_precision",
            "roc_auc",
            "training_jaccard_5",
        }

        required_instance_columns = {
            "project",
            "method",
            "class_name",
            "risk_score",
            "defective",
            "loc",
        }

        if not required_result_columns.issubset(results.columns):
            raise ValueError(
                "The experiment summary is missing required columns."
            )

        if not required_instance_columns.issubset(instances.columns):
            raise ValueError(
                "The instance results are missing required columns."
            )

        for project_name, group in results.groupby("project"):
            reference = None

            for method_name in group["method"].drop_duplicates():
                subset = instances.loc[
                    instances["project"].eq(project_name)
                    & instances["method"].eq(method_name)
                ]

                if subset.empty or subset["class_name"].duplicated().any():
                    raise ValueError(
                        f"Missing or duplicate predictions for "
                        f"{project_name}/{method_name}."
                    )

                identities = (
                    subset.set_index("class_name")["defective"]
                    .sort_index()
                )

                if reference is not None and not identities.equals(reference):
                    raise ValueError(
                        f"Inconsistent class predictions for {project_name}. "
                        "Use a completed full experiment run."
                    )

                reference = identities

        research_ready = True

    except (AssertionError, ValueError, OSError, KeyError) as error:
        research_error = str(error)


# ============================================================
# MAIN DASHBOARD TABS
# ============================================================

tab_upload, tab_research, tab_workflow = st.tabs(
    [
        "Analyze New Project",
        "Research Experiments",
        "Project Workflow",
    ]
)


# ============================================================
# TAB 1 - ANALYZE NEW JAVA PROJECT
# ============================================================

with tab_upload:

    st.header("Analyze Your Java Project")

    st.write(
        "Upload a ZIP containing Java source files. Extract software "
        "metrics and evaluate the project using three cross-project "
        "defect prediction methods."
    )

    with st.form("java_project_upload_form", clear_on_submit=False):

        uploaded_java_zip = st.file_uploader(
            "Upload Java project (.zip)",
            type=["zip"],
            help="Upload a ZIP containing your Java source files.",
        )

        analyze_project = st.form_submit_button(
            "Extract Metrics and Analyze",
            type="primary",
            use_container_width=True,
        )

    if analyze_project:

        if uploaded_java_zip is None:
            st.error("Please upload a Java project ZIP first.")

        else:
            zip_bytes = uploaded_java_zip.getvalue()
            upload_hash = hashlib.sha256(zip_bytes).hexdigest()

            temp_zip_path = None

            try:
                with st.spinner(
                    "Extracting Java metrics and fitting prediction models..."
                ):

                    with tempfile.NamedTemporaryFile(
                        suffix=".zip",
                        delete=False,
                    ) as temp_zip:
                        temp_zip.write(zip_bytes)
                        temp_zip_path = Path(temp_zip.name)

                    metrics_df, extraction_info = extract_java_project(
                        temp_zip_path
                    )

                    if metrics_df.empty:
                        raise ValueError(
                            "No Java classes were found in the uploaded ZIP."
                        )

                    if len(metrics_df) < 2:
                        raise ValueError(
                            "At least two Java classes are required "
                            "for the current three-model workflow."
                        )

                    predictions, inference_summary, _ = (
                        run_project_inference(metrics_df)
                    )

                    st.session_state["xcpdp_upload_hash"] = upload_hash
                    st.session_state["xcpdp_upload_metrics"] = metrics_df
                    st.session_state["xcpdp_upload_predictions"] = predictions
                    st.session_state["xcpdp_upload_summary"] = inference_summary
                    st.session_state["xcpdp_upload_extraction"] = extraction_info

                st.success(
                    "Java project analysis completed successfully."
                )

            except Exception as error:
                st.error(f"Project analysis failed: {error}")

            finally:
                if temp_zip_path and temp_zip_path.exists():
                    temp_zip_path.unlink()

    # --------------------------------------------------------
    # DISPLAY ANALYZED PROJECT
    # --------------------------------------------------------

    if "xcpdp_upload_predictions" in st.session_state:

        predictions = st.session_state["xcpdp_upload_predictions"]
        summary = st.session_state["xcpdp_upload_summary"]
        extraction = st.session_state["xcpdp_upload_extraction"]
        uploaded_metrics = st.session_state["xcpdp_upload_metrics"]

        st.divider()
        st.subheader("Project Overview")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Java Classes",
            f"{summary['classes_analyzed']:,}",
        )

        col2.metric(
            "Java Files",
            f"{extraction['java_files']:,}",
        )

        col3.metric(
            "Software Metrics",
            len(extraction["metric_columns"]),
        )

        col4.metric(
            "Prediction Methods",
            len(summary["methods"]),
        )

        st.caption(
            f"Source benchmark: {', '.join(summary['source_projects'])} "
            f"({summary['source_classes']:,} classes)"
        )

        # ----------------------------------------------------
        # EXTRACTED METRICS
        # ----------------------------------------------------

        with st.expander(
            "View extracted software metrics",
            expanded=False,
        ):

            st.dataframe(
                uploaded_metrics,
                use_container_width=True,
                hide_index=True,
            )

            st.download_button(
                "Download Extracted Metrics",
                data=uploaded_metrics.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name="xcpdp_extracted_metrics.csv",
                mime="text/csv",
                key="download_extracted_metrics",
            )

        # ----------------------------------------------------
        # MODEL SELECTION AND CLASS RANKING
        # ----------------------------------------------------

        st.subheader("Defect Risk Ranking")

        selected_method_name = st.selectbox(
            "Prediction method",
            list(UPLOAD_METHODS.keys()),
            key="upload_prediction_method",
        )

        selected_method = UPLOAD_METHODS[selected_method_name]

        selected_predictions = predictions.loc[
            predictions["model"].eq(selected_method)
        ].copy()

        if selected_predictions.empty:
            st.warning(
                "No predictions were returned for this model."
            )

        else:
            selected_predictions = selected_predictions.sort_values(
                "risk_score",
                ascending=False,
            ).reset_index(drop=True)

            selected_predictions.insert(
                0,
                "Rank",
                range(1, len(selected_predictions) + 1),
            )

            display_columns = [
                "Rank",
                "class_name",
                "source_file",
                "risk_score",
                "predicted_class",
                "top_3_metrics",
                "outside_source_range",
            ]

            st.dataframe(
                selected_predictions[display_columns],
                use_container_width=True,
                hide_index=True,
                column_config={
                    "risk_score": st.column_config.ProgressColumn(
                        "Model Risk Score",
                        min_value=0,
                        max_value=1,
                        format="%.4f",
                    ),
                    "predicted_class": st.column_config.NumberColumn(
                        "Model Class",
                        help="Threshold = 0.5",
                    ),
                    "outside_source_range": st.column_config.CheckboxColumn(
                        "Outside Source Range",
                    ),
                },
            )

            st.download_button(
                "Download Predictions as CSV",
                data=selected_predictions.drop(
                    columns=["Rank"]
                ).to_csv(index=False).encode("utf-8"),
                file_name=f"xcpdp_{selected_method}_predictions.csv",
                mime="text/csv",
                key="download_upload_predictions",
            )

            # ------------------------------------------------
            # INDIVIDUAL CLASS EXPLANATION
            # ------------------------------------------------

            st.divider()
            st.subheader("Explain Individual Class Prediction")

            class_options = list(range(len(selected_predictions)))

            def class_label(index):
                row = selected_predictions.iloc[index]
                return (
                    f"{row['class_name']} - {row['source_file']}"
                )

            selected_index = st.selectbox(
                "Choose a Java class",
                class_options,
                format_func=class_label,
                key="upload_explanation_class",
            )

            selected_row = selected_predictions.iloc[selected_index]

            explanation_col1, explanation_col2 = st.columns(2)

            explanation_col1.metric(
                "Model Risk Score",
                f"{selected_row['risk_score']:.4f}",
            )

            explanation_col2.metric(
                "Predicted Model Class",
                str(int(selected_row["predicted_class"])),
            )

            st.caption(
                "The model assigns class 1 when the score is at least 0.5. "
                "This is a model decision threshold, not a calibrated "
                "defect probability threshold."
            )

            if selected_row["outside_source_range"]:
                st.warning(
                    "One or more metrics fall outside the benchmark source "
                    "ranges. Interpret this prediction with additional caution."
                )

            shap_columns = [
                column
                for column in selected_predictions.columns
                if column.startswith("shap_")
            ]

            explanation_rows = []

            for column in shap_columns:

                contribution = float(selected_row[column])

                explanation_rows.append(
                    {
                        "Metric": column.replace("shap_", ""),
                        "SHAP Contribution": contribution,
                        "Effect": (
                            "Raises model score"
                            if contribution > 0
                            else "Lowers model score"
                        ),
                    }
                )

            explanation_df = pd.DataFrame(explanation_rows)

            if not explanation_df.empty:

                explanation_df["Absolute Contribution"] = (
                    explanation_df["SHAP Contribution"].abs()
                )

                explanation_df = explanation_df.sort_values(
                    "Absolute Contribution",
                    ascending=False,
                )

                st.markdown("#### Strongest Metric Contributions")

                top_explanations = explanation_df.head(10).sort_values(
                    "SHAP Contribution"
                ).copy()

                top_explanations["Direction"] = top_explanations[
                    "SHAP Contribution"
                ].apply(
                    lambda value: (
                        "Positive" if value > 0 else "Negative"
                    )
                )

                explanation_chart = (
                    alt.Chart(top_explanations)
                    .mark_bar(cornerRadiusEnd=4)
                    .encode(
                        x=alt.X(
                            "SHAP Contribution:Q",
                            title="Contribution to model log-odds",
                        ),
                        y=alt.Y(
                            "Metric:N",
                            sort="-x",
                            title=None,
                        ),
                        color=alt.Color(
                            "Direction:N",
                            scale=alt.Scale(
                                domain=["Positive", "Negative"],
                                range=["#d97757", "#258c83"],
                            ),
                            legend=None,
                        ),
                        tooltip=[
                            "Metric",
                            alt.Tooltip(
                                "SHAP Contribution:Q",
                                format=".5f",
                            ),
                            "Effect",
                        ],
                    )
                    .properties(height=300)
                )

                st.altair_chart(
                    explanation_chart,
                    use_container_width=True,
                )

                st.dataframe(
                    explanation_df.head(10).drop(
                        columns=["Absolute Contribution"]
                    ),
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "SHAP Contribution": st.column_config.NumberColumn(
                            format="%.5f"
                        )
                    },
                )

                st.caption(
                    "Positive contributions increase the model's log-odds "
                    "score; negative contributions decrease it. These are "
                    "model attributions, not causal explanations of defects."
                )

            else:
                st.info(
                    "No SHAP contribution columns were returned for this model."
                )

    else:
        st.info(
            "Upload a Java project ZIP above to begin metric extraction "
            "and cross-project defect prediction."
        )


# ============================================================
# TAB 2 - RESEARCH EXPERIMENT EXPLORER
# ============================================================

with tab_research:

    st.header("Research Experiments")

    st.write(
        "Explore saved leave-one-project-out experiments, compare "
        "cross-project prediction methods and inspect benchmark classes."
    )

    if not runs:

        st.error(
            "Experiment results not found. Ensure the dashboard folder "
            "is inside the x-cpdp project root, beside reports and src."
        )

    elif research_error:

        st.error(
            f"Could not read compatible experiment reports: {research_error}"
        )

    elif not research_ready:

        st.info(
            "Select a completed research experiment in the sidebar."
        )

    else:

        # ----------------------------------------------------
        # PROJECT AND METHOD SELECTION
        # ----------------------------------------------------

        left, right = st.columns(2)

        available_projects = [
            project
            for project in PROJECTS
            if project in results.project.unique()
        ]

        if not available_projects:
            st.error("No supported benchmark projects found.")

        else:

            project = left.selectbox(
                "Held-out project",
                available_projects,
                format_func=PROJECTS.get,
                key="research_project",
            )

            available_methods = [
                method
                for method in METHODS
                if method in results.loc[
                    results.project.eq(project), "method"
                ].unique()
            ]

            if not available_methods:
                st.error(
                    "No prediction methods found for this project."
                )

            else:

                method = right.selectbox(
                    "Model for class ranking",
                    available_methods,
                    format_func=METHODS.get,
                    key="research_method",
                )

                rows = instances.loc[
                    instances.project.eq(project)
                    & instances.method.eq(method)
                ].copy()

                comparison = results.loc[
                    results.project.eq(project)
                    & results.method.isin(METHODS)
                ].copy()

                if rows.empty:
                    st.error(
                        "No class predictions are available for this selection."
                    )

                else:

                    selected = comparison.loc[
                        comparison.method.eq(method)
                    ].iloc[0]

                    # ----------------------------------------
                    # PROJECT OVERVIEW
                    # ----------------------------------------

                    st.subheader("Project Overview")

                    cols = st.columns(4)

                    cols[0].metric(
                        "Java Classes",
                        f"{len(rows):,}",
                    )

                    cols[1].metric(
                        "Recorded Defective",
                        f"{int(rows.defective.sum()):,}",
                        help="Historical benchmark labels, not model predictions.",
                    )

                    cols[2].metric(
                        "Defective Share",
                        f"{rows.defective.mean():.1%}",
                    )

                    cols[3].metric(
                        "Model ROC-AUC",
                        f"{selected.roc_auc:.3f}",
                        help="Ranking quality: 0.5 is chance and 1.0 is perfect.",
                    )

                    st.caption(
                        "Each model was trained on other projects. "
                        "Adaptation methods also used unlabelled target "
                        "metrics. Target defect labels were used for evaluation."
                    )

                    # ----------------------------------------
                    # MODEL COMPARISON
                    # ----------------------------------------

                    st.divider()
                    st.subheader("01 - Compare the Models")

                    metric = st.radio(
                        "Comparison measure",
                        [
                            "Average precision",
                            "Explanation stability",
                        ],
                        horizontal=True,
                        key="research_comparison_measure",
                    )

                    column = (
                        "average_precision"
                        if metric == "Average precision"
                        else "training_jaccard_5"
                    )

                    comparison = comparison.copy()
                    comparison["Model"] = comparison.method.map(METHODS)

                    chart = (
                        alt.Chart(comparison)
                        .mark_bar(
                            cornerRadiusTopLeft=5,
                            cornerRadiusTopRight=5,
                        )
                        .encode(
                            x=alt.X(
                                "Model:N",
                                sort=list(METHODS.values()),
                                axis=alt.Axis(labelAngle=0),
                                title=None,
                            ),
                            y=alt.Y(
                                f"{column}:Q",
                                scale=alt.Scale(domain=[0, 1]),
                                title=metric,
                            ),
                            color=alt.Color(
                                "Model:N",
                                scale=alt.Scale(
                                    domain=list(METHODS.values()),
                                    range=[
                                        "#3868ed",
                                        "#12a89d",
                                        "#e4a13b",
                                    ],
                                ),
                                legend=None,
                            ),
                            tooltip=[
                                "Model:N",
                                alt.Tooltip(
                                    f"{column}:Q",
                                    format=".4f",
                                ),
                            ],
                        )
                        .properties(height=270)
                    )

                    st.altair_chart(
                        chart,
                        use_container_width=True,
                    )

                    if column == "average_precision":
                        st.caption(
                            "Higher is better: average precision measures "
                            "how well defective classes appear near the top "
                            "of the ranking. It is not accuracy."
                        )
                    else:
                        st.caption(
                            "Higher is more consistent: top-5 Jaccard "
                            "compares sets of important explanation metrics "
                            "across retraining runs. Stability does not "
                            "establish correctness."
                        )

                    # ----------------------------------------
                    # CLASS RANKING
                    # ----------------------------------------

                    st.divider()
                    st.subheader("02 - Classes to Inspect First")

                    st.caption(
                        "Risk scores rank inspection priority. They are not "
                        "calibrated probabilities or proof that a class "
                        "contains a defect."
                    )

                    a, b = st.columns([3, 1])

                    query = a.text_input(
                        "Find a class",
                        placeholder="Type part of a class name, e.g. Task",
                        key="research_class_search",
                    )

                    limit = b.selectbox(
                        "Rows to display",
                        [10, 25, 50, 100],
                        key="research_row_limit",
                    )

                    ranked = rows.sort_values(
                        ["risk_score", "class_name"],
                        ascending=[False, True],
                    ).reset_index(drop=True)

                    ranked.insert(
                        0,
                        "Rank",
                        ranked.index + 1,
                    )

                    filtered = ranked.loc[
                        ranked.class_name.str.contains(
                            query,
                            case=False,
                            regex=False,
                            na=False,
                        )
                    ]

                    display = filtered[
                        [
                            "Rank",
                            "class_name",
                            "risk_score",
                            "loc",
                            "defective",
                        ]
                    ].rename(
                        columns={
                            "class_name": "Class",
                            "risk_score": "Risk score",
                            "loc": "Lines of code",
                            "defective": "Recorded defect",
                        }
                    )

                    st.dataframe(
                        display.head(limit),
                        hide_index=True,
                        use_container_width=True,
                        column_config={
                            "Risk score": st.column_config.ProgressColumn(
                                min_value=0,
                                max_value=1,
                                format="%.4f",
                            ),
                            "Class": st.column_config.TextColumn(
                                width="large",
                            ),
                        },
                    )

                    st.caption(
                        f"Showing {min(limit, len(display))} of "
                        f"{len(display)} matching classes. "
                        "Recorded defect: 1 = defective, "
                        "0 = no defect recorded. Rank is relative "
                        "to the whole project."
                    )

                    st.download_button(
                        "Download Matching Rankings",
                        data=display.to_csv(
                            index=False
                        ).encode("utf-8"),
                        file_name=f"{project}_{method}_rankings.csv",
                        mime="text/csv",
                        key="download_research_rankings",
                    )

                    # ----------------------------------------
                    # FOOTER
                    # ----------------------------------------

                    st.divider()

                    st.caption(
                        f"Saved experiment: {run} | "
                        "20 structural metrics | "
                        "Class-level Java benchmarks"
                    )


# ============================================================
# TAB 3 - COMPLETE PROJECT WORKFLOW
# ============================================================

with tab_workflow:

    st.header("X-CPDP Project Workflow")

    st.write(
        "An overview of the complete system, from Java project "
        "analysis to cross-project research experiments."
    )

    workflow_type = st.radio(
        "Select workflow",
        [
            "User Workflow - New Java Project Analysis",
            "Research Workflow - Cross-Project Experiments",
        ],
        horizontal=True,
        key="workflow_type",
    )

    st.divider()

    # --------------------------------------------------------
    # USER WORKFLOW
    # --------------------------------------------------------

    if workflow_type == "User Workflow - New Java Project Analysis":

        st.subheader("User Workflow")
        st.caption(
            "End-to-end flow for analyzing an uploaded Java project."
        )

        user_flow = """
        digraph UserWorkflow {
            graph [
                rankdir=TB,
                bgcolor="transparent",
                pad="0.25",
                nodesep="0.35",
                ranksep="0.48",
                splines=ortho
            ];

            node [
                shape=box,
                style="rounded,filled",
                fontname="Arial",
                fontsize=11,
                margin="0.20,0.13",
                color="#64748b",
                penwidth=1.3
            ];

            edge [
                color="#64748b",
                penwidth=1.5,
                arrowsize=0.8
            ];

            start [
                label="USER UPLOADS JAVA PROJECT ZIP",
                fillcolor="#dbeafe",
                color="#3b82f6"
            ];

            extract [
                label="Extract ZIP and locate Java source files",
                fillcolor="#ede9fe",
                color="#8b5cf6"
            ];

            metrics [
                label="JAVA METRIC EXTRACTION\\nClass-level software metrics",
                fillcolor="#ede9fe",
                color="#8b5cf6"
            ];

            features [
                label="Prepare feature matrix\\nAlign 20 benchmark metrics",
                fillcolor="#dcfce7",
                color="#16a34a"
            ];

            source [
                label="Load benchmark source data\\nANT + CAMEL + IVY + JEDIT",
                fillcolor="#dbeafe",
                color="#3b82f6"
            ];

            models [
                label="RUN THREE PREDICTION METHODS",
                fillcolor="#fef3c7",
                color="#d97706"
            ];

            logistic [
                label="Logistic Regression\\n(No adaptation)",
                fillcolor="#ffedd5",
                color="#ea580c"
            ];

            coral [
                label="CORAL + Mean",
                fillcolor="#ffedd5",
                color="#ea580c"
            ];

            tca [
                label="Linear TCA",
                fillcolor="#ffedd5",
                color="#ea580c"
            ];

            prediction [
                label="Generate class-level model scores\\nand predicted model classes",
                fillcolor="#fef3c7",
                color="#d97706"
            ];

            ranking [
                label="RANK JAVA CLASSES\\nHighest model risk score first",
                fillcolor="#dcfce7",
                color="#16a34a"
            ];

            shap [
                label="SHAP EXPLAINABILITY\\nIdentify important metric contributions",
                fillcolor="#fce7f3",
                color="#db2777"
            ];

            output [
                label="DASHBOARD OUTPUT\\nRisk ranking | Metric explanations\\nCSV downloads",
                fillcolor="#dbeafe",
                color="#3b82f6"
            ];

            start -> extract -> metrics -> features;
            source -> models;
            features -> models;

            models -> logistic;
            models -> coral;
            models -> tca;

            {rank=same; logistic; coral; tca;}

            logistic -> prediction;
            coral -> prediction;
            tca -> prediction;

            prediction -> ranking -> shap -> output;
        }
        """

        st.graphviz_chart(user_flow, use_container_width=True)

            # --------------------------------------------------------
    # RESEARCH WORKFLOW
    # --------------------------------------------------------

    else:

        st.subheader("Research Workflow")
        st.caption(
            "Leave-one-project-out cross-project defect prediction "
            "using four Java benchmark datasets."
        )

        research_flow = """
        digraph ResearchWorkflow {
            graph [
                rankdir=TB,
                bgcolor="transparent",
                pad="0.25",
                nodesep="0.35",
                ranksep="0.48",
                splines=ortho
            ];

            node [
                shape=box,
                style="rounded,filled",
                fontname="Arial",
                fontsize=11,
                margin="0.20,0.13",
                color="#64748b",
                penwidth=1.3
            ];

            edge [
                color="#64748b",
                penwidth=1.5,
                arrowsize=0.8
            ];

            data [
                label="JAVA BENCHMARK DATASETS",
                fillcolor="#dbeafe",
                color="#3b82f6"
            ];

            ant [
                label="ANT 1.7",
                fillcolor="#ede9fe",
                color="#8b5cf6"
            ];

            camel [
                label="CAMEL 1.6",
                fillcolor="#ede9fe",
                color="#8b5cf6"
            ];

            ivy [
                label="IVY 2.0",
                fillcolor="#ede9fe",
                color="#8b5cf6"
            ];

            jedit [
                label="JEDIT 4.2",
                fillcolor="#ede9fe",
                color="#8b5cf6"
            ];

            {rank=same; ant; camel; ivy; jedit;}

            data -> ant;
            data -> camel;
            data -> ivy;
            data -> jedit;

            preprocess [
                label="DATA PREPROCESSING\\n20 structural metrics\\nFeature and defect-label preparation",
                fillcolor="#dcfce7",
                color="#16a34a"
            ];

            lopo [
                label="LEAVE-ONE-PROJECT-OUT EXPERIMENT\\nSelect one project as target",
                fillcolor="#fef3c7",
                color="#d97706"
            ];

            source [
                label="SOURCE PROJECTS\\nOther three projects provide training data",
                fillcolor="#dbeafe",
                color="#3b82f6"
            ];

            target [
                label="TARGET PROJECT\\nUnlabelled target metrics for prediction\\nLabels reserved for evaluation",
                fillcolor="#dbeafe",
                color="#3b82f6"
            ];

            methods [
                label="TRAIN AND APPLY THREE METHODS",
                fillcolor="#fef3c7",
                color="#d97706"
            ];

            baseline [
                label="BASELINE\\nLogistic Regression",
                fillcolor="#ffedd5",
                color="#ea580c"
            ];

            coral [
                label="DOMAIN ADAPTATION\\nCORAL + Mean",
                fillcolor="#ffedd5",
                color="#ea580c"
            ];

            tca [
                label="DOMAIN ADAPTATION\\nLinear TCA",
                fillcolor="#ffedd5",
                color="#ea580c"
            ];

            {rank=same; baseline; coral; tca;}

            scores [
                label="PREDICT DEFECT RISK SCORES\\nRank target-project Java classes",
                fillcolor="#dcfce7",
                color="#16a34a"
            ];

            evaluation [
                label="EVALUATE AGAINST HELD-OUT LABELS\\nROC-AUC | Average Precision\\nTop-20% Recall",
                fillcolor="#fce7f3",
                color="#db2777"
            ];

            stability [
                label="EXPLANATION STABILITY\\nTop-5 feature Jaccard comparison",
                fillcolor="#fce7f3",
                color="#db2777"
            ];

            shap [
                label="SHAP EXPLAINABILITY\\nInterpret important metric contributions",
                fillcolor="#ede9fe",
                color="#8b5cf6"
            ];

            results [
                label="RESEARCH RESULTS\\nMethod comparison | Rankings\\nCharts | Saved experiment reports",
                fillcolor="#dbeafe",
                color="#3b82f6"
            ];

            ant -> preprocess;
            camel -> preprocess;
            ivy -> preprocess;
            jedit -> preprocess;

            preprocess -> lopo -> source;
            lopo -> target;

            source -> methods;
            target -> methods;

            methods -> baseline;
            methods -> coral;
            methods -> tca;

            baseline -> scores;
            coral -> scores;
            tca -> scores;

            scores -> evaluation;
            evaluation -> stability;
            stability -> shap;
            shap -> results;
        }
        """

        st.graphviz_chart(research_flow, use_container_width=True)

        st.info(
            "The experiment is repeated with each of ANT, CAMEL, "
            "IVY and JEDIT as the held-out target. The other three "
            "projects act as source projects in each iteration."
        )

    st.divider()

    st.subheader("Project Components")

    component_col1, component_col2, component_col3 = st.columns(3)

    component_col1.markdown(
        "**Data Layer**\n\n"
        "- Four Java benchmark projects\n"
        "- 20 software metrics\n"
        "- Defect labels"
    )

    component_col2.markdown(
        "**Model Layer**\n\n"
        "- Logistic Regression\n"
        "- CORAL adaptation\n"
        "- Linear TCA"
    )

    component_col3.markdown(
        "**Explainability Layer**\n\n"
        "- SHAP contributions\n"
        "- Risk ranking\n"
        "- Evaluation and comparison"
    )
