import hashlib

import streamlit as st
import pandas as pd

import predictor


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Predictive Maintenance AI",
    page_icon="⚙️",
    layout="wide"
)


# ============================================================
# 2. RUL RISK CLASSIFICATION
# ============================================================

def classify_rul(rul):

    if rul <= 20:
        return "Critical"

    elif rul <= 50:
        return "High"

    elif rul <= 100:
        return "Moderate"

    else:
        return "Low"


# ============================================================
# 3. SHAP EXPLANATION DISPLAY
# ============================================================

def display_shap_explanation(input_data):

    st.write(
        "This explanation identifies the features that "
        "contribute most to the model's predicted "
        "Remaining Useful Life."
    )

    try:

        explanation = predictor.explain_prediction(
            input_data,
            top_n=10
        )

        st.subheader("Top SHAP Feature Contributions")

        st.dataframe(
            explanation,
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Feature Contribution Chart")

        chart_data = (
            explanation
            .set_index("Feature")["SHAP_Value"]
            .sort_values()
        )

        st.bar_chart(chart_data)

        st.caption(
            "Positive SHAP values increase predicted RUL, "
            "while negative SHAP values decrease predicted RUL. "
            "These values explain model behavior and do not "
            "establish causal relationships."
        )

    except Exception as e:

        st.error(
            f"SHAP explanation failed: {e}"
        )


# ============================================================
# 4. DASHBOARD HEADER
# ============================================================

st.title("⚙️ Predictive Maintenance AI")

st.subheader(
    "Explainable Equipment Failure Prediction"
)

st.markdown(
    "Estimate Remaining Useful Life (RUL) using "
    "multivariate engine sensor measurements."
)

st.divider()

st.info(
    "Enter actual sensor readings or upload a CSV containing "
    "the 24 required model features. Predictions are estimates."
)

st.caption(
    "Project-defined RUL risk thresholds: "
    "Critical ≤ 20 cycles, High > 20–50 cycles, "
    "Moderate > 50–100 cycles, and Low > 100 cycles. "
    "These are research-prototype categories, not certified "
    "maintenance standards."
)


# ============================================================
# 5. INPUT MODE
# ============================================================

mode = st.radio(
    "Choose input method",
    [
        "Manual Sensor Input",
        "Upload CSV"
    ],
    horizontal=True
)


# ============================================================
# MODE 1: MANUAL SENSOR INPUT
# ============================================================

if mode == "Manual Sensor Input":

    st.header("Engine Sensor Measurements")

    st.caption(
        "Enter actual operating settings and sensor readings. "
        "Zero values are placeholders, not real measurements."
    )

    with st.form("sensor_form"):

        st.subheader("Operating Settings")

        setting_cols = st.columns(3)

        input_values = {}

        for i, feature in enumerate(
            ["setting_1", "setting_2", "setting_3"]
        ):

            with setting_cols[i]:

                input_values[feature] = st.number_input(
                    feature,
                    value=0.0,
                    format="%.6f"
                )

        st.divider()

        st.subheader("Engine Sensor Readings")

        sensor_features = [
            feature
            for feature in predictor.feature_columns
            if feature not in [
                "setting_1",
                "setting_2",
                "setting_3"
            ]
        ]

        sensor_cols = st.columns(3)

        for i, feature in enumerate(sensor_features):

            with sensor_cols[i % 3]:

                input_values[feature] = st.number_input(
                    feature,
                    value=0.0,
                    format="%.6f"
                )

        submitted = st.form_submit_button(
            "Predict Remaining Useful Life",
            type="primary",
            use_container_width=True
        )

    # --------------------------------------------------------
    # MANUAL PREDICTION
    # --------------------------------------------------------

    if submitted:

        input_df = pd.DataFrame(
            [
                {
                    col: input_values[col]
                    for col in predictor.feature_columns
                }
            ]
        )

        try:

            result = predictor.predict_rul(input_df)

            # Manual input does not have a verified Engine ID
            result.insert(
                0,
                "Engine_ID",
                "Manual Input"
            )

            # Add risk category
            result["Risk_Category"] = (
                result["Predicted_RUL"].apply(
                    classify_rul
                )
            )

            st.divider()

            st.header("Prediction Results")

            predicted_rul = result[
                "Predicted_RUL"
            ].iloc[0]

            risk_category = result[
                "Risk_Category"
            ].iloc[0]

            condition_cluster = result[
                "Condition_Cluster"
            ].iloc[0]

            # Prediction metrics
            col1, col2, col3 = st.columns(3)

            with col1:

                st.metric(
                    "Predicted Remaining Useful Life",
                    f"{predicted_rul:.2f} cycles"
                )

            with col2:

                st.metric(
                    "Risk Category",
                    risk_category
                )

            with col3:

                st.metric(
                    "Operating Condition Cluster",
                    int(condition_cluster)
                )

            # Risk messages
            if risk_category == "Critical":

                st.error(
                    "Critical Risk: Immediate attention recommended."
                )

            elif risk_category == "High":

                st.warning(
                    "High Risk: Maintenance should be prioritized."
                )

            elif risk_category == "Moderate":

                st.info(
                    "Moderate Risk: Monitor the engine closely."
                )

            else:

                st.success(
                    "Low Risk: Lower predicted maintenance urgency."
                )

            # Detailed prediction
            st.subheader("Detailed Prediction")

            st.dataframe(
                result,
                use_container_width=True,
                hide_index=True
            )

            # SHAP explanation
            st.divider()

            st.header("Individual Engine Explanation")

            display_shap_explanation(input_df)

        except Exception as e:

            st.error(
                f"Prediction failed: {e}"
            )


# ============================================================
# MODE 2: CSV UPLOAD
# ============================================================

else:

    st.header("Upload Sensor Data")

    uploaded_file = st.file_uploader(
        "Upload your sensor data CSV",
        type=["csv"],
        accept_multiple_files=False
    )

    if uploaded_file is not None:

        try:

            # Read uploaded CSV
            file_bytes = uploaded_file.getvalue()

            # Identify file using its actual contents
            file_signature = hashlib.sha256(
                file_bytes
            ).hexdigest()

            input_df = pd.read_csv(uploaded_file)

            # Validate empty CSV
            if input_df.empty:

                st.error(
                    "The uploaded CSV file is empty."
                )

            else:

                # ------------------------------------------------
                # ENGINE ID HANDLING
                # ------------------------------------------------

                if "engine_id" in input_df.columns:

                    engine_ids = (
                        input_df["engine_id"]
                        .reset_index(drop=True)
                    )

                elif "Engine_ID" in input_df.columns:

                    engine_ids = (
                        input_df["Engine_ID"]
                        .reset_index(drop=True)
                    )

                else:

                    engine_ids = pd.Series(
                        range(1, len(input_df) + 1),
                        name="Engine_ID"
                    )

                    st.warning(
                        "No Engine ID column found. "
                        "Temporary row-based IDs have been generated."
                    )

                # ------------------------------------------------
                # DATA PREVIEW
                # ------------------------------------------------

                st.subheader("Uploaded Data Preview")

                st.dataframe(
                    input_df.head(),
                    use_container_width=True
                )

                # ------------------------------------------------
                # REQUIRED FEATURE VALIDATION
                # ------------------------------------------------

                missing = [
                    col
                    for col in predictor.feature_columns
                    if col not in input_df.columns
                ]

                if missing:

                    st.error(
                        f"Missing required columns: {missing}"
                    )

                else:

                    st.success(
                        f"CSV loaded successfully: "
                        f"{len(input_df)} rows detected."
                    )

                    # --------------------------------------------
                    # GENERATE BATCH PREDICTIONS
                    # --------------------------------------------

                    if st.button(
                        "Predict RUL for Uploaded Data",
                        type="primary"
                    ):

                        try:

                            result = predictor.predict_rul(
                                input_df
                            )

                            # Add Engine IDs
                            result.insert(
                                0,
                                "Engine_ID",
                                engine_ids.values
                            )

                            # Add risk categories
                            result["Risk_Category"] = (
                                result["Predicted_RUL"].apply(
                                    classify_rul
                                )
                            )

                            # Save results in session state
                            st.session_state["csv_result"] = (
                                result
                            )

                            st.session_state["csv_input"] = (
                                input_df.copy()
                            )

                            st.session_state["csv_engine_ids"] = (
                                engine_ids.copy()
                            )

                            st.session_state["csv_signature"] = (
                                file_signature
                            )

                        except Exception as e:

                            st.error(
                                f"Prediction failed: {e}"
                            )

                    # --------------------------------------------
                    # DISPLAY RESULTS FOR CURRENT CSV
                    # --------------------------------------------

                    if (
                        st.session_state.get("csv_signature")
                        == file_signature
                        and "csv_result" in st.session_state
                    ):

                        result = st.session_state[
                            "csv_result"
                        ]

                        input_df = st.session_state[
                            "csv_input"
                        ]

                        engine_ids = st.session_state[
                            "csv_engine_ids"
                        ]

                        st.divider()

                        st.header("Prediction Results")

                        # ----------------------------------------
                        # DASHBOARD SUMMARY METRICS
                        # ----------------------------------------

                        total_engines = len(result)

                        critical_count = (
                            result["Risk_Category"] == "Critical"
                        ).sum()

                        high_count = (
                            result["Risk_Category"] == "High"
                        ).sum()

                        moderate_count = (
                            result["Risk_Category"] == "Moderate"
                        ).sum()

                        low_count = (
                            result["Risk_Category"] == "Low"
                        ).sum()

                        average_rul = (
                            result["Predicted_RUL"].mean()
                        )

                        col1, col2, col3, col4 = st.columns(4)

                        with col1:

                            st.metric(
                                "Total Engines",
                                total_engines
                            )

                        with col2:

                            st.metric(
                                "Critical Risk",
                                critical_count
                            )

                        with col3:

                            st.metric(
                                "High Risk",
                                high_count
                            )

                        with col4:

                            st.metric(
                                "Average RUL",
                                f"{average_rul:.2f} cycles"
                            )

                        # ----------------------------------------
                        # RISK ALERTS
                        # ----------------------------------------

                        if critical_count > 0:

                            st.error(
                                f"{critical_count} engine(s) "
                                "classified as Critical Risk."
                            )

                        if high_count > 0:

                            st.warning(
                                f"{high_count} engine(s) "
                                "classified as High Risk."
                            )

                        if moderate_count > 0:

                            st.info(
                                f"{moderate_count} engine(s) "
                                "classified as Moderate Risk."
                            )

                        if low_count > 0:

                            st.success(
                                f"{low_count} engine(s) "
                                "classified as Low Risk."
                            )

                        # ----------------------------------------
                        # DETAILED PREDICTION TABLE
                        # ----------------------------------------

                        st.subheader(
                            "Detailed Prediction Results"
                        )

                        st.dataframe(
                            result,
                            use_container_width=True,
                            hide_index=True
                        )

                        # ----------------------------------------
                        # INDIVIDUAL ENGINE SHAP EXPLANATION
                        # ----------------------------------------

                        st.divider()

                        st.subheader(
                            "Individual Engine Explanation"
                        )

                        selected_index = st.selectbox(
                            "Select Engine ID",
                            options=list(range(len(input_df))),
                            format_func=lambda i: str(
                                engine_ids.iloc[i]
                            )
                        )

                        selected_engine = input_df.iloc[
                            [selected_index]
                        ][predictor.feature_columns]

                        display_shap_explanation(
                            selected_engine
                        )

                        # ----------------------------------------
                        # PREDICTED RUL DISTRIBUTION
                        # ----------------------------------------

                        st.subheader(
                            "Predicted RUL Distribution"
                        )

                        chart_data = (
                            result["Predicted_RUL"]
                            .value_counts(bins=10)
                            .sort_index()
                        )

                        st.bar_chart(
                            chart_data
                        )

                        # ----------------------------------------
                        # RISK CATEGORY DISTRIBUTION
                        # ----------------------------------------

                        st.subheader(
                            "Risk Category Distribution"
                        )

                        risk_distribution = (
                            result["Risk_Category"]
                            .value_counts()
                            .reindex(
                                [
                                    "Critical",
                                    "High",
                                    "Moderate",
                                    "Low"
                                ],
                                fill_value=0
                            )
                        )

                        st.bar_chart(
                            risk_distribution
                        )

                        # ----------------------------------------
                        # DOWNLOAD PREDICTIONS
                        # ----------------------------------------

                        st.divider()

                        st.download_button(
                            label="Download Predictions CSV",
                            data=result.to_csv(
                                index=False
                            ).encode("utf-8"),
                            file_name="rul_predictions.csv",
                            mime="text/csv"
                        )

        except Exception as e:

            st.error(
                f"Could not process the uploaded CSV: {e}"
            )


# ============================================================
# 6. FOOTER
# ============================================================

st.divider()

st.caption(
    "Research Project | Explainable Multivariate Time-Series AI "
    "for Early Equipment Failure Prediction Under Changing "
    "Operating Conditions"
)
