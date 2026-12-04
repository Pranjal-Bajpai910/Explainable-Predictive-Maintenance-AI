
import os
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from xgboost import XGBRegressor


# ============================================================
# 1. ARTIFACT PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

ARTIFACT_DIR = os.path.join(
    BASE_DIR,
    "final_model_artifacts"
)

MODEL_PATH = os.path.join(
    ARTIFACT_DIR,
    "xgboost_rul_model.json"
)

SCALER_PATH = os.path.join(
    ARTIFACT_DIR,
    "feature_scaler.pkl"
)

FEATURE_PATH = os.path.join(
    ARTIFACT_DIR,
    "feature_columns.pkl"
)

CONDITION_SCALER_PATH = os.path.join(
    ARTIFACT_DIR,
    "condition_scaler.pkl"
)

KMEANS_PATH = os.path.join(
    ARTIFACT_DIR,
    "condition_kmeans.pkl"
)


# ============================================================
# 2. CHECK ARTIFACT FILES
# ============================================================

required_artifacts = [
    MODEL_PATH,
    SCALER_PATH,
    FEATURE_PATH,
    CONDITION_SCALER_PATH,
    KMEANS_PATH
]

missing_artifacts = [
    path for path in required_artifacts
    if not os.path.isfile(path)
]

if missing_artifacts:
    raise FileNotFoundError(
        "Missing model artifacts:\n"
        + "\n".join(missing_artifacts)
    )


# ============================================================
# 3. LOAD TRAINED ARTIFACTS
# ============================================================

model = XGBRegressor()

model.load_model(MODEL_PATH)

scaler = joblib.load(SCALER_PATH)

feature_columns = joblib.load(FEATURE_PATH)

condition_scaler = joblib.load(
    CONDITION_SCALER_PATH
)

condition_model = joblib.load(
    KMEANS_PATH
)


# ============================================================
# 4. OPERATING CONDITION SETTINGS
# ============================================================

setting_columns = [
    "setting_1",
    "setting_2",
    "setting_3"
]


# ============================================================
# 5. INPUT VALIDATION AND PREPROCESSING
# ============================================================

def prepare_input(input_data):

    # Validate input type
    if not isinstance(input_data, pd.DataFrame):
        raise TypeError(
            "Input must be a pandas DataFrame."
        )

    # Validate empty input
    if input_data.empty:
        raise ValueError(
            "Input data cannot be empty."
        )

    # Validate required model features
    missing_columns = [
        col for col in feature_columns
        if col not in input_data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required features: {missing_columns}"
        )

    # Extract features in the exact training order
    X = input_data[feature_columns].copy()

    # Convert features to numeric values
    try:
        X = X.astype(float)

    except (ValueError, TypeError):
        raise ValueError(
            "All model features must contain numeric values."
        )

    # Validate missing and infinite values
    if not np.isfinite(X.to_numpy()).all():
        raise ValueError(
            "Input contains missing or infinite values."
        )

    # Apply the trained feature scaler
    X_scaled = scaler.transform(X)

    # Validate scaled data
    if not np.isfinite(X_scaled).all():
        raise ValueError(
            "Scaled input contains invalid values."
        )

    return X, X_scaled


# ============================================================
# 6. RUL PREDICTION FUNCTION
# ============================================================

def predict_rul(input_data):

    # Validate and preprocess input
    _, X_scaled = prepare_input(input_data)

    # Predict Remaining Useful Life
    predictions = model.predict(X_scaled)

    # Prevent negative RUL predictions
    predictions = np.maximum(
        predictions,
        0
    )

    # Extract operating condition settings
    settings = input_data[setting_columns].copy()

    # Convert settings to numeric
    try:
        settings = settings.astype(float)

    except (ValueError, TypeError):
        raise ValueError(
            "Operating condition settings must be numeric."
        )

    # Validate settings
    if not np.isfinite(settings.to_numpy()).all():
        raise ValueError(
            "Operating conditions contain missing or infinite values."
        )

    # Scale operating conditions
    settings_scaled = condition_scaler.transform(
        settings
    )

    # Identify operating condition clusters
    clusters = condition_model.predict(
        settings_scaled
    )

    # Create prediction results
    results = pd.DataFrame({
        "Predicted_RUL": predictions,
        "Condition_Cluster": clusters
    })

    return results


# ============================================================
# 7. INDIVIDUAL SHAP EXPLANATION
# ============================================================

def explain_prediction(input_data, top_n=5):

    # Validate top_n
    if (
        not isinstance(top_n, (int, np.integer))
        or isinstance(top_n, (bool, np.bool_))
        or top_n < 1
    ):
        raise ValueError(
            "top_n must be a positive integer."
        )

    # Validate and preprocess input
    X, X_scaled = prepare_input(
        input_data
    )

    # SHAP explanation supports one row at a time
    if len(X) != 1:
        raise ValueError(
            "SHAP explanation supports one engine at a time."
        )

    # Convert scaled input to XGBoost DMatrix
    dmatrix = xgb.DMatrix(
        X_scaled,
        feature_names=feature_columns
    )

    # Calculate SHAP contributions
    shap_contributions = model.get_booster().predict(
        dmatrix,
        pred_contribs=True
    )

    # Extract feature contributions
    contributions = shap_contributions[0, :-1]

    # Create explanation dataframe
    explanation = pd.DataFrame({
        "Feature": feature_columns,
        "Input_Value": X.iloc[0].to_numpy(),
        "SHAP_Value": contributions
    })

    # Interpret contribution direction
    explanation["Effect"] = np.where(
        explanation["SHAP_Value"] >= 0,
        "Increases predicted RUL",
        "Decreases predicted RUL"
    )

    # Calculate absolute contribution magnitude
    explanation["Absolute_SHAP"] = (
        explanation["SHAP_Value"].abs()
    )

    # Sort by contribution importance
    explanation = explanation.sort_values(
        by="Absolute_SHAP",
        ascending=False
    )

    # Select top features
    explanation = explanation.head(
        min(top_n, len(explanation))
    )

    # Return clean explanation table
    explanation = explanation.drop(
        columns=["Absolute_SHAP"]
    ).reset_index(drop=True)

    return explanation
