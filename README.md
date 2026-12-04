# Explainable Multivariate Time-Series AI for Early Equipment Failure Prediction Under Changing Operating Conditions

## Overview

This project presents an AI-based predictive maintenance system that estimates the Remaining Useful Life (RUL) of aircraft engines using multivariate sensor data. The system uses machine learning to identify potential equipment degradation, estimate remaining useful life, categorize maintenance risk, and explain individual predictions.

The project uses the NASA C-MAPSS FD004 dataset and an XGBoost regression model. Operating conditions are analyzed using K-Means clustering, while SHAP-based explanations help interpret the contribution of individual sensor features to the model's predictions.

A Streamlit web application provides an interactive interface for individual engine predictions, batch predictions through CSV uploads, risk classification, visualizations, and model explanations.

---

## Problem Statement

Industrial equipment and aircraft engines gradually degrade under changing operational conditions. Unexpected failures can result in operational downtime, maintenance costs, safety risks, and reduced equipment availability.

Traditional maintenance approaches, such as scheduled maintenance and reactive maintenance, may not accurately reflect the actual health condition of equipment.

The objective of this project is to develop a machine learning-based predictive maintenance system that estimates the Remaining Useful Life of an engine from historical multivariate sensor measurements and provides interpretable predictions to support maintenance decision-making.

---

## Objectives

- Predict the Remaining Useful Life (RUL) of engines using multivariate sensor data.
- Analyze engine operating conditions using clustering techniques.
- Develop a machine learning regression model for RUL prediction.
- Incorporate explainability to understand the contribution of individual sensor features.
- Categorize predicted engine health into maintenance risk levels.
- Develop an interactive application for individual and batch predictions.
- Provide visualizations and downloadable prediction results.

---

## Dataset

### NASA C-MAPSS

The project uses the NASA Commercial Modular Aero-Propulsion System Simulation (C-MAPSS) dataset.

**Dataset subset:** FD004

FD004 contains simulated engine degradation data under multiple operational conditions and multiple fault modes, making it suitable for investigating remaining useful life prediction under varying operating conditions.

Dataset characteristics:

| Property | Value |
|---|---|
| Dataset | NASA C-MAPSS |
| Subset | FD004 |
| Training engines | 249 |
| Training records | 61,249 |
| Testing engines | 248 |
| Testing records | 41,214 |
| Operational settings | 3 |
| Sensor measurements | 21 |
| Total model features | 24 |

The dataset includes operational settings, sensor measurements, engine identifiers, and cycle information.

The model uses the three operational settings and 21 sensor measurements as input features.

### Dataset Source

NASA Prognostics Center of Excellence:

https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/

The C-MAPSS dataset is commonly used for research in prognostics, predictive maintenance, and Remaining Useful Life estimation.

---

## Methodology

The project follows a machine learning pipeline consisting of data preprocessing, feature preparation, operating-condition analysis, model training, evaluation, explainability, and application development.

### 1. Data Preprocessing

The sensor data is prepared for machine learning by:

- Extracting engine operational settings and sensor measurements.
- Organizing observations by engine and operating cycle.
- Preparing the input features required by the model.
- Applying feature scaling using a fitted scaler.
- Separating training and validation engines to avoid engine-level data leakage.

The validation data is separated at the engine level rather than randomly splitting individual rows.

### 2. Operating-Condition Clustering

K-Means clustering is applied to the engine operational settings to identify operating-condition groups.

The three operational settings are scaled before clustering.

The clustering component provides an operating-condition cluster identifier for each prediction, allowing predictions to be analyzed in the context of different operating conditions.

### 3. Remaining Useful Life Prediction

XGBoost Regression is used to estimate the Remaining Useful Life of an engine.

The model learns relationships between sensor measurements, operating settings, and engine degradation patterns.

The trained model is saved and reused by the prediction application without requiring retraining whenever the application starts.

### 4. Model Evaluation

The model is evaluated using regression metrics:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R-squared (R²)

These metrics measure prediction error and the model's ability to capture variation in Remaining Useful Life.

### 5. Explainable AI Using SHAP

SHAP-based explanations are integrated into the prediction pipeline using the native TreeSHAP contribution functionality of XGBoost.

The explanation identifies the sensor features contributing most strongly to an individual prediction.

Features with positive SHAP values push the prediction toward a higher RUL, while features with negative SHAP values push it toward a lower RUL relative to the model's baseline prediction.

The application displays the most influential features and their contribution values.

SHAP explanations represent model behavior and do not establish physical causation.

---

## System Architecture

The system follows this pipeline:

1. Sensor data input
2. Data validation and preprocessing
3. Feature scaling
4. Operating-condition clustering
5. XGBoost RUL prediction
6. Risk categorization
7. SHAP explanation
8. Dashboard visualization
9. Prediction export

---

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation and preprocessing |
| NumPy | Numerical computation |
| Scikit-learn | Feature scaling and K-Means clustering |
| XGBoost | Remaining Useful Life regression |
| SHAP | Model explainability |
| Streamlit | Interactive web application |
| Matplotlib | Visualization |
| Joblib | Saving and loading model artifacts |

---

## Application Features
---

## Application Screenshots

### Dashboard
![Dashboard](screenshots/Dashboard.png)

### Single Engine Prediction — Input
![Single Prediction Input](screenshots/Single_Prediction_Input.png)

### Single Engine Prediction — Result
![Single Prediction Result](screenshots/Single_Prediction_Result.png)

### Batch Prediction
![Batch Prediction](screenshots/Batch_Prediction.png)

### Risk Classification
![Risk Classification](screenshots/Risk_Classification.png)

---


### 1. Manual Sensor Input

Users can enter operating settings and sensor measurements for an individual engine and generate an RUL prediction.

### 2. Batch Prediction

Users can upload a CSV file containing multiple engines to generate predictions for all records.

### 3. Engine Identification

Engine IDs are preserved in batch prediction results to associate predictions with individual engines.

### 4. Remaining Useful Life Prediction

The system estimates the Remaining Useful Life of each engine using the trained XGBoost model.

### 5. Risk Classification

Predicted RUL values are categorized into maintenance risk levels.

| Predicted RUL | Risk Category |
|---|---|
| ≤ 20 cycles | Critical |
| 21–50 cycles | High |
| 51–100 cycles | Moderate |
| > 100 cycles | Low |

These thresholds are project-defined classification rules and are not intended to represent universally validated maintenance standards.

### 6. Operating-Condition Identification

Each prediction includes an operating-condition cluster assigned using the trained K-Means model.

### 7. Explainability

The application provides feature-level SHAP explanations for individual engine predictions.

### 8. Dashboard Visualizations

The dashboard includes prediction summaries, risk-level information, prediction tables, and RUL distribution visualizations.

### 9. Downloadable Results

Users can download batch prediction results as a CSV file for further analysis.

---
## Experimental Results and Explainability

### SHAP Feature Importance
![SHAP Feature Importance](results/SHAP_Feature_Importance.png)

### Predicted RUL Distribution
![RUL Distribution](results/RUL_Distribution.png)

### Actual vs Predicted RUL
![Actual vs Predicted RUL](results/Actual_vs_Predicted_RUL.png)

### Operating Condition Clustering
![Condition Clustering](results/Condition_Clustering.png)

## Project Structure

```text
predictive-maintenance-ai/
│
├── app.py
├── predictor.py
├── requirements.txt
├── README.md
│
├── final_model_artifacts/
│   ├── xgboost_rul_model.json
│   ├── condition_kmeans.pkl
│   ├── condition_scaler.pkl
│   ├── feature_scaler.pkl
│   └── feature_columns.pkl
│
├── results/
│   └── Experimental graphs and evaluation results
│
├── screenshots/
│   └── Application screenshots
│
└── .gitignore

---

## Installation and Setup

### Prerequisites

- Python 3.10 or compatible version
- pip
- Git (optional)

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
```

Navigate to the project directory:

```bash
cd predictive-maintenance-ai
```

### 2. Create a Virtual Environment

Windows:

```bash
python -m venv venv
```

Activate the environment:

```bash
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser, usually at:

```text
http://localhost:8501
```

---

## Model Artifacts

The trained model and preprocessing artifacts are stored in the `final_model_artifacts` directory.

| Artifact | Description |
|---|---|
| `xgboost_rul_model.json` | Trained XGBoost regression model |
| `feature_scaler.pkl` | Feature preprocessing scaler |
| `feature_columns.pkl` | Required model feature names and order |
| `condition_scaler.pkl` | Scaler for operational settings |
| `condition_kmeans.pkl` | Trained operating-condition clustering model |

These artifacts are loaded by `predictor.py` during application execution.

---

## Results

The project evaluates RUL predictions using regression metrics.

Previously reported validation results for the XGBoost model:

| Metric | Result |
|---|---:|
| MAE | 42.7253 |
| RMSE | 59.8285 |
| R² | 0.5450 |

These results should be interpreted according to the exact validation protocol and target definition used during model evaluation.

Additional experiments, comparisons, condition-wise performance analysis, and NASA scoring results should be documented in the final research report using their respective experimental configurations.

---

## Limitations

- The model is trained and evaluated using simulated engine degradation data.
- Results on simulated data may not directly generalize to real-world aircraft engines or industrial machinery.
- Prediction accuracy depends on the quality and distribution of sensor measurements.
- Operating-condition clusters represent groups identified by the clustering algorithm and do not necessarily correspond to predefined physical operating states.
- SHAP explains the model's learned behavior but does not establish causal relationships between sensors and mechanical failure.
- Risk thresholds are predefined for this project and require domain validation before real maintenance deployment.
- The system is a research prototype and is not certified for operational aircraft maintenance or safety-critical decision-making.

---

## Future Scope

Potential future improvements include:

- Evaluation on additional C-MAPSS subsets.
- Comparison with other machine learning and deep learning models.
- Improved operating-condition-aware modeling.
- Condition-specific model evaluation.
- Advanced time-series architectures.
- Integration with real-world sensor streams.
- More extensive explainability analysis.
- Validation using real industrial maintenance data.
- Deployment with monitoring and model-update capabilities.

---

## Conclusion

This project demonstrates an end-to-end machine learning-based predictive maintenance workflow for estimating the Remaining Useful Life of aircraft engines.

By combining XGBoost regression, operating-condition clustering, SHAP explainability, and an interactive Streamlit application, the system provides engine-level predictions and interpretable information to support predictive maintenance analysis.

The project serves as a research prototype for exploring data-driven equipment health monitoring and early failure prediction under varying operating conditions.

---

## Authors

**Pranjal Bajpai**  
**Priyanshu Tiwari**

Final-Year B.Tech Computer Science Engineering – Data Science

---

## Disclaimer

This project is developed for academic and research purposes. The predictions are experimental and should not be used as the sole basis for real-world maintenance, aviation safety, or critical operational decisions.
