# CHAPTER 1: INTRODUCTION

## 1.1 Background

Modern industrial systems and aircraft engines operate under complex and varying conditions. Continuous operation, mechanical stress, temperature variations, and component degradation can gradually affect equipment performance and reliability. Unexpected equipment failures may result in operational downtime, increased maintenance costs, reduced efficiency, and potential safety risks.

Traditional maintenance strategies generally include reactive maintenance, where equipment is repaired after failure, and preventive maintenance, where maintenance is performed at predetermined intervals. Although these approaches are widely used, they may not accurately reflect the actual health condition of equipment. Performing maintenance too early may result in unnecessary costs, while performing maintenance too late may lead to unexpected failures.

Predictive maintenance offers an alternative approach by utilizing sensor measurements, historical operational data, and machine learning techniques to estimate equipment health and identify potential failures before they occur.

One important concept in predictive maintenance is Remaining Useful Life (RUL), which represents the estimated amount of operating time or cycles remaining before an equipment component reaches a defined failure condition. Accurate RUL estimation can support maintenance planning, improve equipment availability, and reduce unnecessary maintenance activities.

With the advancement of machine learning and data analytics, multivariate sensor data can be analyzed to identify patterns associated with equipment degradation. However, equipment operating conditions may change over time, making RUL prediction a challenging problem.

This project investigates a machine learning-based approach for estimating the Remaining Useful Life of aircraft engines using multivariate sensor measurements while considering variations in operating conditions and incorporating explainability into model predictions.

## 1.2 Problem Statement

Aircraft engines and other complex mechanical systems generate large amounts of sensor data during operation. These measurements contain information related to operating conditions, performance variations, and gradual degradation.

Predicting equipment failure using sensor data is challenging because degradation patterns may vary across engines and operating conditions. A machine learning model may generate useful predictions, but interpreting the factors influencing these predictions is also important for practical maintenance analysis.

The problem addressed in this project is the development of a predictive maintenance system capable of estimating engine Remaining Useful Life from multivariate sensor data, identifying operating-condition groups, and providing interpretable explanations of individual predictions.

The proposed system uses the NASA C-MAPSS FD004 dataset, an XGBoost regression model, operating-condition clustering, and SHAP-based explainability to develop an interactive predictive maintenance application.

## 1.3 Aim of the Project

The primary aim of this project is to develop an explainable machine learning-based predictive maintenance system for estimating the Remaining Useful Life of aircraft engines using multivariate time-series sensor data under varying operating conditions.

## 1.4 Objectives

The objectives of the project are:

1. To analyze multivariate sensor data associated with aircraft engine degradation.
2. To preprocess and prepare operational settings and sensor measurements for machine learning.
3. To develop an XGBoost regression model for Remaining Useful Life prediction.
4. To analyze operating conditions using K-Means clustering.
5. To evaluate model performance using appropriate regression metrics.
6. To incorporate SHAP-based explainability for understanding feature contributions to individual predictions.
7. To categorize engine predictions into maintenance risk levels.
8. To develop an interactive Streamlit application supporting manual and batch predictions.
9. To visualize prediction results and provide downloadable reports for further analysis.

## 1.5 Scope of the Project

This project focuses on data-driven predictive maintenance using the NASA C-MAPSS FD004 dataset.

The scope includes data preprocessing, model training, validation, Remaining Useful Life prediction, operating-condition clustering, model explainability, and application development.

The system supports individual engine predictions through manual sensor inputs and batch predictions through CSV file uploads. It also provides engine identification, risk categorization, operating-condition cluster information, prediction visualizations, and SHAP explanations.

The project is developed as an academic research prototype. It does not include deployment on actual aircraft engines, integration with live industrial sensor systems, or certification for safety-critical maintenance decisions.

## 1.6 Proposed Approach

The proposed system follows a machine learning pipeline consisting of the following stages:

1. **Data Acquisition:** Obtain the NASA C-MAPSS FD004 dataset containing engine operational settings and sensor measurements.
2. **Data Preprocessing:** Prepare the dataset, organize engine observations, and process model input features.
3. **Feature Scaling:** Apply appropriate scaling to the model input features and operating settings.
4. **Operating-Condition Analysis:** Apply K-Means clustering to scaled operational settings to identify operating-condition groups.
5. **Model Training:** Train an XGBoost regression model to estimate Remaining Useful Life.
6. **Model Evaluation:** Evaluate the model using regression metrics on engine-separated validation data.
7. **Explainability:** Use SHAP contributions to analyze the influence of individual sensor features on predictions.
8. **Risk Classification:** Categorize predictions into predefined maintenance risk levels.
9. **Application Development:** Implement an interactive Streamlit application for prediction, analysis, visualization, and result export.

## 1.7 Significance of the Project

Predictive maintenance can help organizations move from fixed maintenance schedules toward data-driven maintenance planning.

The developed system demonstrates how machine learning techniques can be used to analyze sensor measurements and estimate equipment Remaining Useful Life. The inclusion of operating-condition clustering allows predictions to be associated with operational groups, while explainability techniques provide insight into the model's behavior.

The project also demonstrates the integration of a trained machine learning model into a user-facing application, making predictions and analytical results accessible through an interactive interface.

## 1.8 Organization of the Report

The report is organized into chapters covering the introduction, literature review, problem definition, methodology, dataset preparation, model development, experimental evaluation, explainability analysis, application development, and conclusions.

The literature review discusses existing approaches to predictive maintenance and Remaining Useful Life estimation. The methodology chapters describe the dataset, preprocessing, operating-condition clustering, and model development. The experimental chapters evaluate the model and analyze its predictions. The final chapters describe the application, limitations, conclusions, and potential future improvements.

# CHAPTER 2: LITERATURE REVIEW

## 2.1 Introduction

Predictive maintenance has become an important research area in engineering and industrial systems. The availability of sensor data and advances in machine learning have made it possible to estimate equipment degradation and predict failures before they occur.

Remaining Useful Life (RUL) prediction is one of the major research problems in prognostics and health management. It involves estimating the remaining operating time or cycles before a component reaches a defined failure condition.

Researchers have investigated several approaches for RUL estimation, including statistical methods, traditional machine learning algorithms, ensemble learning, and deep learning architectures. More recently, explainable artificial intelligence has received attention because understanding the reasons behind a model's predictions is important in maintenance-related applications.

This chapter reviews existing research related to predictive maintenance, the NASA C-MAPSS dataset, machine learning-based RUL estimation, operating-condition analysis, and explainable AI.

## 2.2 Predictive Maintenance and Remaining Useful Life Estimation

Predictive maintenance uses equipment condition information and historical operational data to estimate potential failures and support maintenance planning.

Unlike reactive maintenance, which responds after equipment failure, predictive maintenance attempts to identify degradation before failure occurs. This can help reduce unexpected downtime and improve maintenance planning.

Remaining Useful Life estimation is a central task in predictive maintenance. It provides an estimate of how much useful operating time remains before a component reaches its failure condition.

RUL prediction is challenging because equipment degradation is often nonlinear. Sensor measurements may also vary due to operating conditions, measurement noise, differences between individual engines, and different degradation patterns.

Therefore, an effective RUL prediction approach must learn useful relationships from sensor measurements while accounting for variations in equipment behavior.

## 2.3 NASA C-MAPSS Dataset in Predictive Maintenance Research

The NASA Commercial Modular Aero-Propulsion System Simulation (C-MAPSS) dataset is widely used for research on aircraft engine degradation and Remaining Useful Life estimation.

The dataset contains simulated turbofan engine degradation trajectories. Each observation includes an engine identifier, operating cycle, operational settings, and sensor measurements.

The dataset is divided into four subsets: FD001, FD002, FD003, and FD004. These subsets represent different combinations of operating conditions and fault modes.

FD004 is particularly relevant to research involving multiple operating conditions because it contains multiple operating conditions and multiple fault modes.

The dataset provides an opportunity to investigate how sensor behavior changes during engine degradation and how machine learning models can estimate remaining useful life from multivariate measurements.

The present project uses FD004 to investigate RUL prediction under varying operating conditions.

## 2.4 Machine Learning Approaches for RUL Prediction

Traditional machine learning algorithms have been used to estimate Remaining Useful Life from historical sensor measurements.

Regression techniques learn relationships between input features and remaining useful life values. Tree-based algorithms are particularly useful when the relationship between sensor measurements and equipment degradation is nonlinear.

Ensemble learning methods combine multiple decision trees or other predictive models to improve prediction performance and capture complex relationships.

### 2.4.1 Random Forest

Random Forest is an ensemble learning algorithm that combines predictions from multiple decision trees. It can model nonlinear relationships and reduce the variance associated with individual decision trees.

Random Forest has been used in predictive maintenance applications because it can process multiple sensor features and provide feature-importance information.

### 2.4.2 Gradient Boosting

Gradient boosting builds predictive models sequentially, with each new model attempting to reduce errors made by previous models.

This approach can capture complex relationships in structured datasets and is commonly applied to regression and classification problems.

### 2.4.3 XGBoost

XGBoost is an optimized gradient boosting framework introduced by Chen and Guestrin (2016).

It uses regularized tree boosting and computational optimizations to provide an efficient approach for supervised learning.

In this project, XGBoost regression is used to estimate engine Remaining Useful Life from operational settings and sensor measurements.

The selection of XGBoost is motivated by its ability to model nonlinear relationships in structured tabular data and its compatibility with feature-contribution-based explainability methods.

## 2.5 Operating Conditions and Their Influence on RUL Prediction

Aircraft engines operate under different conditions. Changes in operating settings can influence sensor measurements even when the underlying equipment degradation level is similar.

This creates a challenge for RUL prediction because a model must distinguish patterns associated with operating conditions from patterns associated with equipment degradation.

The NASA C-MAPSS dataset includes subsets with different operating-condition configurations. FD004 contains multiple operating conditions and multiple fault modes, making it a challenging dataset for RUL prediction.

Clustering algorithms can be used to group observations according to similarities in operating settings.

K-Means is a widely used unsupervised learning algorithm that partitions observations into a predefined number of clusters based on feature similarity.

In the present project, K-Means clustering is applied to scaled operational settings to identify operating-condition groups. The resulting cluster identifiers are included in the prediction output to support operating-condition analysis.

The cluster assignment is an analytical grouping and should not be interpreted as a verified physical classification of engine operating states.

## 2.6 Explainable Artificial Intelligence in Predictive Maintenance

Machine learning models can produce accurate predictions while remaining difficult to interpret. In maintenance applications, understanding the factors influencing a prediction can be important for evaluating model behavior.

Explainable Artificial Intelligence (XAI) refers to techniques that help interpret and understand the predictions made by machine learning models.

One widely used explainability method is SHAP, introduced by Lundberg and Lee (2017).

SHAP is based on Shapley values from cooperative game theory. It assigns contribution values to input features to explain how they influence a model's output.

SHAP explanations can be used at two levels:

- **Global explanation:** Identifies features that are influential across a dataset or group of predictions.
- **Local explanation:** Explains the contribution of features to an individual prediction.

Alomari, Andó, and Baptista (2023) investigated interpretable approaches for aircraft engine RUL prediction using feature engineering, dimensionality reduction, feature selection, and machine learning models.

Research published in 2024 on SHAP-based aerospace prognostics also investigated temporal changes in feature importance and sensor contributions during engine degradation.

These studies demonstrate the relevance of explainability in aircraft engine prognostics.

In the present project, SHAP contributions are used to explain individual XGBoost RUL predictions. The explanations indicate how individual sensor features influence the predicted RUL relative to the model's baseline output.

SHAP values describe model behavior and should not be interpreted as proof of physical causation.

## 2.7 Review of Relevant Research

The following studies provide a foundation for the proposed project.

### Study 1: Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation

Saxena and colleagues (2008) presented work on damage propagation modeling for aircraft engine run-to-failure simulation.

The research is associated with the development and use of simulated engine degradation data for prognostics research. The NASA C-MAPSS benchmark provides a basis for evaluating methods that estimate remaining useful life from engine sensor measurements.

**Relevance:** This work provides background for using simulated engine degradation trajectories in predictive maintenance research.

### Study 2: XGBoost: A Scalable Tree Boosting System

Chen and Guestrin (2016) introduced XGBoost, a scalable tree boosting system designed for efficient and accurate machine learning.

The method incorporates regularization and computational optimizations to improve gradient-boosted decision tree learning.

**Relevance:** This research provides the algorithmic foundation for the XGBoost regression model used in this project.

### Study 3: A Unified Approach to Interpreting Model Predictions

Lundberg and Lee (2017) introduced SHAP, a unified framework for interpreting machine learning predictions using Shapley values.

The approach assigns feature contribution values to explain individual model outputs and provides a consistent framework for feature attribution.

**Relevance:** This work provides the theoretical foundation for the SHAP-based explanations integrated into the project's prediction pipeline.

### Study 4: Advancing Aircraft Engine RUL Predictions: An Interpretable Integrated Approach of Feature Engineering and Aggregated Feature Importance

Alomari, Andó, and Baptista (2023) investigated an interpretable approach to aircraft engine RUL prediction involving feature engineering, dimensionality reduction, feature selection, and machine learning.

The research highlights the importance of combining prediction performance with analysis of influential features.

**Relevance:** This study supports the importance of feature analysis and interpretability in aircraft engine RUL prediction.

### Study 5: SHAP-Based Insights for Aerospace Prognostics and Health Management

A 2024 study investigated SHAP-based feature importance, dependencies, robustness, and interaction analysis for aerospace prognostics.

The work examined how sensor feature importance can vary across operational phases of an aircraft engine's lifecycle.

**Relevance:** This research supports investigating sensor contributions in engine health prediction rather than relying only on overall model accuracy.

### Study 6: Interpretable Ensemble Remaining Useful Life Prediction Enables Dynamic Maintenance Scheduling for Aircraft Engines

Özcan (2025) proposed an interpretable ensemble-based RUL prediction approach that combines multiple gradient boosting models and uses SHAP for model explanation.

The study also considered maintenance scheduling based on predicted remaining useful life.

**Relevance:** This work demonstrates the continued research interest in combining RUL prediction, model interpretability, and maintenance decision support.

## 2.8 Research Gap and Project Motivation

Existing research demonstrates the effectiveness of machine learning and deep learning methods for aircraft engine RUL prediction. Research has also investigated operating-condition variation, sensor feature importance, and explainable AI techniques.

However, prediction accuracy alone does not provide a complete understanding of model behavior. It is also useful to investigate how operating-condition groups relate to predictions and how sensor features contribute to individual RUL estimates.

Motivated by these considerations, this project develops an integrated predictive maintenance prototype using:

1. XGBoost regression for Remaining Useful Life estimation.
2. K-Means clustering for grouping operational settings.
3. SHAP contributions for explaining individual model predictions.
4. Risk categorization for presenting predicted RUL in maintenance-oriented groups.
5. A Streamlit application for interactive prediction and analysis.

The project focuses on integrating these components into a single workflow and evaluating the resulting system on the NASA C-MAPSS FD004 dataset.

The integration itself is not claimed as a new machine learning algorithm. Its research value must be assessed through experimental evaluation, operating-condition analysis, and transparent discussion of limitations.

## 2.9 Summary

This chapter reviewed predictive maintenance, Remaining Useful Life estimation, the NASA C-MAPSS dataset, machine learning approaches, operating-condition clustering, and explainable artificial intelligence.

The reviewed literature establishes the importance of accurate RUL prediction and interpretable model behavior in aircraft engine prognostics.

Based on this background, the present project uses XGBoost regression, K-Means clustering, and SHAP-based explanations to develop an interactive predictive maintenance system using the FD004 dataset.

The next chapter presents the problem definition, proposed system architecture, and detailed methodology.

---

# CHAPTER 3: PROBLEM DEFINITION AND PROPOSED METHODOLOGY

## 3.1 Introduction

This chapter describes the problem addressed by the proposed predictive maintenance system and explains the methodology used to estimate the Remaining Useful Life (RUL) of aircraft engines.

The proposed approach uses multivariate sensor measurements from the NASA C-MAPSS FD004 dataset. It combines XGBoost regression for RUL prediction, K-Means clustering for operating-condition identification, and SHAP-based explanations for interpreting individual predictions.

The methodology also includes data preprocessing, feature scaling, engine-wise validation, model evaluation, risk categorization, and integration into a Streamlit application.

## 3.2 Problem Definition

Aircraft engines operate under different conditions and generate multiple sensor measurements during operation. These measurements reflect variations in engine behavior and may contain information associated with equipment degradation.

Estimating the Remaining Useful Life of an engine from sensor measurements is challenging because:

1. Sensor measurements are multivariate and may have complex relationships.
2. Operating conditions can influence sensor behavior.
3. Different engines may exhibit different degradation patterns.
4. RUL prediction involves estimating a continuous numerical value.
5. Predictions from machine learning models may be difficult to interpret without explainability techniques.

The problem can be formulated as a supervised regression task.

Let the input feature vector for an engine observation be represented as:

\[
X = [s_1,s_2,s_3,x_1,x_2,\ldots,x_{21}]
\]

where:

- \(s_1,s_2,s_3\) represent the three operational settings.
- \(x_1,x_2,\ldots,x_{21}\) represent the 21 sensor measurements.

The objective is to estimate the Remaining Useful Life:

\[
\hat{y} = f(X)
\]

where:

- \(f\) represents the trained XGBoost regression model.
- \(X\) represents the input features.
- \(\hat{y}\) represents the predicted Remaining Useful Life.

The system also identifies an operating-condition cluster and generates feature-level explanations for individual predictions.

## 3.3 Proposed System

The proposed system consists of five major components:

1. Data preprocessing and feature preparation.
2. Operating-condition clustering.
3. XGBoost-based RUL prediction.
4. SHAP-based explainability.
5. Streamlit-based predictive maintenance application.

Each component performs a specific task within the overall predictive maintenance workflow.

## 3.4 Dataset Preparation

The NASA C-MAPSS FD004 dataset is used for model development and evaluation.

The training dataset contains observations from 249 engines, while the test dataset contains observations from 248 engines.

Each observation includes:

- Engine identifier.
- Operating cycle.
- Three operational settings.
- Twenty-one sensor measurements.

The operational settings and sensor measurements form the 24 input features used by the prediction model.

The dataset is organized by engine and operating cycle to maintain the relationship between observations and individual engines.

The Remaining Useful Life values are used as the target variable during supervised model training.

## 3.5 Data Preprocessing

Data preprocessing is performed to prepare the sensor measurements for machine learning.

The main preprocessing activities include:

### 3.5.1 Feature Selection

The three operational settings and 21 sensor measurements are selected as model input features.

This produces a total of 24 input features.

Engine identifiers and cycle information are used for data organization and target preparation rather than being included as model input features.

### 3.5.2 Data Validation

Input data is checked to ensure that the required feature columns are available.

The prediction pipeline also checks for empty input data, missing required features, non-numeric values, and invalid numerical values.

### 3.5.3 Feature Scaling

Feature scaling is applied using a fitted preprocessing scaler.

The same saved scaler is reused during inference to maintain consistency between model training and prediction.

The operational settings are also processed using a separate fitted scaler before K-Means clustering.

## 3.6 Training and Validation Strategy

To reduce data leakage between training and validation data, the dataset is divided at the engine level.

The previously implemented split contains:

| Dataset | Number of Engines |
|---|---:|
| Training | 199 |
| Validation | 50 |
| Total | 249 |

All observations belonging to an individual engine are kept within the same partition.

This prevents observations from the same engine from appearing in both training and validation datasets.

The validation dataset is used to evaluate the model's ability to predict RUL for engines not included in the training partition.

## 3.7 Operating-Condition Clustering

Operating conditions can influence sensor measurements and equipment behavior.

To analyze these variations, K-Means clustering is applied to the three operational settings.

### 3.7.1 K-Means Algorithm

K-Means is an unsupervised learning algorithm that partitions data points into a predefined number of clusters.

The algorithm assigns observations to clusters based on their distance from cluster centroids.

The objective function can be expressed as:

\[
J = \sum_{i=1}^{K}\sum_{x \in C_i}
\|x-\mu_i\|^2
\]

where:

- \(K\) represents the number of clusters.
- \(C_i\) represents the observations assigned to cluster \(i\).
- \(x\) represents an observation.
- \(\mu_i\) represents the centroid of cluster \(i\).

### 3.7.2 Application in the Proposed System

The three operational settings are scaled using a separately fitted condition scaler.

The trained K-Means model then assigns a cluster identifier to each engine observation.

The cluster identifier is included in the prediction output to support operating-condition analysis.

The clustering component operates separately from the XGBoost RUL prediction model. The current implementation does not use the cluster identifier as an additional XGBoost input feature.

## 3.8 XGBoost-Based RUL Prediction

XGBoost regression is used to estimate the Remaining Useful Life of an engine.

XGBoost is a gradient boosting framework that combines multiple decision trees to produce a final prediction.

The model learns relationships between the 24 input features and the corresponding RUL target values.

### 3.8.1 Model Training

The model is trained using the prepared training dataset.

The training process learns patterns associated with engine sensor measurements and degradation.

The trained model is saved as an XGBoost model artifact and reused by the prediction pipeline.

### 3.8.2 Prediction Process

During inference:

1. The input data is validated.
2. The required 24 features are extracted in the expected order.
3. The saved feature scaler transforms the input features.
4. The trained XGBoost model generates RUL predictions.
5. Negative predicted RUL values are clipped to zero.
6. The operating-condition clustering model assigns a cluster identifier.
7. The prediction results are returned in a structured table.

The prediction output includes:

- Predicted Remaining Useful Life.
- Operating-condition cluster identifier.

Engine identification and risk categorization are added by the Streamlit application.

## 3.9 Model Evaluation

The model is evaluated using regression metrics to measure the difference between actual and predicted RUL values.

### 3.9.1 Mean Absolute Error

Mean Absolute Error measures the average absolute difference between actual and predicted values.

\[
MAE = \frac{1}{n}\sum_{i=1}^{n}|y_i-\hat{y}_i|
\]

A lower MAE indicates smaller average prediction errors.

### 3.9.2 Root Mean Squared Error

Root Mean Squared Error measures the square root of the average squared prediction error.

\[
RMSE = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}
\]

RMSE gives greater weight to larger prediction errors.

### 3.9.3 Coefficient of Determination

The coefficient of determination, represented by R², measures how much of the variation in the target variable is explained by the model.

\[
R^2 = 1 -
\frac{\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}
{\sum_{i=1}^{n}(y_i-\bar{y})^2}
\]

A higher R² generally indicates that the model explains more variation in the target values.

## 3.10 Explainable AI Using SHAP

SHAP is integrated into the prediction pipeline to explain individual RUL predictions.

The implementation uses XGBoost's native prediction contribution functionality.

For a given engine observation, the model calculates feature contribution values that explain how individual input features influence the prediction.

The model output can be represented as:

\[
\hat{y} = \phi_0 + \sum_{i=1}^{m}\phi_i
\]

where:

- \(\hat{y}\) represents the model prediction.
- \(\phi_0\) represents the model's baseline contribution.
- \(\phi_i\) represents the contribution of feature \(i\).
- \(m\) represents the number of input features.

Positive SHAP values push the predicted RUL higher relative to the baseline, while negative SHAP values push it lower.

The application displays the most influential features for an individual engine prediction using a contribution table and bar chart.

This makes it possible to investigate which sensor measurements influence a model prediction.

SHAP explanations describe the behavior of the trained model and do not establish causal relationships between sensor measurements and physical engine failure.

## 3.11 Risk Classification

To make predicted RUL values easier to interpret, the application categorizes predictions into four predefined risk levels.

| Predicted RUL | Risk Category |
|---|---|
| ≤ 20 cycles | Critical |
| 21–50 cycles | High |
| 51–100 cycles | Moderate |
| > 100 cycles | Low |

The risk category is determined using the predicted RUL value.

These thresholds are project-defined rules intended for presenting prediction results. They are not independently validated maintenance standards.

## 3.12 Streamlit Application Development

A Streamlit application is developed to provide an interactive interface for the predictive maintenance system.

The application supports two input modes.

### 3.12.1 Manual Sensor Input

Users can enter the three operational settings and 21 sensor measurements for an individual engine.

The application passes the input features to the prediction pipeline and displays the predicted RUL, operating-condition cluster, and risk category.

### 3.12.2 CSV-Based Batch Prediction

Users can upload a CSV file containing sensor measurements for multiple engine observations.

The application validates the required feature columns and generates predictions for the uploaded records.

Engine identifiers are preserved when available. Otherwise, the application generates identifiers for displaying the uploaded records.

### 3.12.3 Dashboard and Visualization

The application presents prediction results using summary metrics, detailed result tables, and RUL distribution visualizations.

It also provides risk classification and downloadable CSV prediction results.

### 3.12.4 Individual Engine Explanation

Users can select an engine from the prediction results to view its SHAP-based explanation.

The explanation displays influential sensor features and their contribution values.

## 3.13 System Architecture and Workflow

The proposed system follows the workflow below:

1. Input NASA C-MAPSS sensor data or manually entered sensor values.
2. Validate and prepare the 24 model input features.
3. Apply the saved feature scaler.
4. Generate the RUL prediction using XGBoost.
5. Apply the operating-condition scaler and K-Means model to identify the condition cluster.
6. Categorize the predicted RUL into a risk level.
7. Generate SHAP contributions for the selected engine.
8. Display results and visualizations through the Streamlit dashboard.
9. Allow users to download batch prediction results.

## 3.14 Summary

This chapter described the problem definition and methodology of the proposed predictive maintenance system.

The system combines XGBoost regression for Remaining Useful Life estimation, K-Means clustering for operating-condition identification, and SHAP-based explanations for interpreting individual predictions.

The methodology also includes preprocessing, engine-wise validation, model evaluation, risk classification, and Streamlit application development.

The next chapter presents the dataset characteristics and preprocessing procedures in greater detail.

# CHAPTER 4: DATASET DESCRIPTION AND DATA PREPROCESSING

## 4.1 Introduction

The performance of a machine learning model depends significantly on the quality, structure, and preparation of the dataset used for training and evaluation.

This project uses the NASA Commercial Modular Aero-Propulsion System Simulation (C-MAPSS) dataset, specifically the FD004 subset, to develop a predictive maintenance system for estimating the Remaining Useful Life (RUL) of aircraft engines.

This chapter describes the dataset structure, its features, data characteristics, target variable, preprocessing procedures, and training-validation data organization.

## 4.2 Dataset Description

The NASA C-MAPSS dataset is a simulated turbofan engine degradation dataset developed for research in prognostics and health management.

It contains multiple engine trajectories recorded over successive operating cycles. Each record includes an engine identifier, cycle number, three operational settings, and 21 sensor measurements.

The dataset is divided into four subsets:

- FD001
- FD002
- FD003
- FD004

This project uses FD004 because it includes multiple operating conditions and multiple fault modes, providing a challenging environment for Remaining Useful Life estimation.

### 4.2.1 FD004 Dataset Statistics

The dataset used in this project has the following characteristics:

| Parameter | Value |
|---|---:|
| Dataset subset | FD004 |
| Training engines | 249 |
| Training records | 61,249 |
| Testing engines | 248 |
| Testing records | 41,214 |
| RUL label records for test engines | 248 |
| Operational settings | 3 |
| Sensor measurements | 21 |
| Total model input features | 24 |

The training data contains multiple observations for each engine, recorded over successive operating cycles.

The test data contains observations from separate engines whose final RUL values are provided through the corresponding RUL label file.

## 4.3 Dataset Structure

Each observation contains the following information:

| Feature | Description |
|---|---|
| Engine ID | Identifies an individual engine |
| Cycle | Operating cycle number |
| Setting 1 | First operational setting |
| Setting 2 | Second operational setting |
| Setting 3 | Third operational setting |
| Sensor 1–21 | Measurements recorded by the engine sensors |

The engine identifier and cycle number are important for organizing the engine degradation trajectories and preparing RUL targets.

The three operational settings and 21 sensor measurements are used as the model input features.

## 4.4 Input Features

The prediction model uses 24 input features.

### 4.4.1 Operational Settings

The three operational settings represent the engine's operating configuration.

They are used in two ways:

1. As part of the 24 input features for XGBoost RUL prediction.
2. As the three input variables for the separate operating-condition clustering component.

### 4.4.2 Sensor Measurements

The dataset contains 21 sensor measurements.

These measurements provide information about different aspects of engine operation and degradation.

The sensor values are used by the XGBoost model to learn relationships between engine measurements and Remaining Useful Life.

### 4.4.3 Model Feature Summary

| Feature Group | Number of Features |
|---|---:|
| Operational settings | 3 |
| Sensor measurements | 21 |
| Total | 24 |

Engine ID and cycle number are not included among the 24 model input features.

## 4.5 Data Quality Assessment

A preliminary data-quality assessment was performed on the training and test datasets.

The previously reported checks indicated:

- No missing values in the inspected training dataset.
- No missing values in the inspected test dataset.
- Consistent dataset structure across the input feature columns.
- Multiple observations associated with individual engine identifiers.

These checks supported the preparation of the dataset for subsequent preprocessing and model development.

## 4.6 Remaining Useful Life Target

Remaining Useful Life represents the number of operating cycles estimated to remain before an engine reaches its defined failure condition.

For a training engine, the RUL at a particular cycle can be calculated using:

\[
RUL_{i,t}=T_i-t
\]

where:

- \(RUL_{i,t}\) represents the Remaining Useful Life of engine \(i\) at cycle \(t\).
- \(T_i\) represents the final observed cycle of engine \(i\) in the training trajectory.
- \(t\) represents the current operating cycle.

This target provides the supervised learning output used to train the regression model.

The model learns to estimate RUL from the operational settings and sensor measurements.

## 4.7 Data Preprocessing

Data preprocessing was performed to prepare the input features for machine learning and ensure consistency between training and inference.

The major preprocessing stages are described below.

### 4.7.1 Feature Selection

The three operational settings and 21 sensor measurements were selected as the model input features.

This resulted in a total of 24 features.

Engine ID and cycle number were retained for data organization and target preparation rather than being passed directly to the prediction model.

### 4.7.2 Feature Validation

The prediction pipeline checks whether all required model features are available in the input data.

It also checks for:

- Empty input data.
- Missing required feature columns.
- Non-numeric feature values.
- Missing or infinite numerical values.

Invalid inputs are rejected with appropriate error messages.

### 4.7.3 Feature Scaling

Feature scaling was applied to the model input features using a fitted scaler.

The same saved feature scaler is used during prediction to ensure that inference data receives the same transformation as the training data.

A separate scaler is used for the three operational settings before applying K-Means clustering.

This separation maintains consistency between the model preprocessing and the operating-condition analysis pipeline.

### 4.7.4 Operating-Condition Preparation

The three operational settings are extracted separately for clustering.

The fitted condition scaler transforms these settings before the trained K-Means model assigns cluster identifiers.

This component is used to identify operating-condition groups and provide additional information alongside RUL predictions.

## 4.8 Operating-Condition Cluster Analysis

The FD004 dataset includes multiple operating conditions.

To investigate these conditions, K-Means clustering is applied to the three scaled operational settings.

The implemented clustering model uses six clusters.

The previously observed training-record distribution across the clusters was:

| Cluster | Training Records |
|---|---:|
| 0 | 7,375 |
| 1 | 7,447 |
| 2 | 7,371 |
| 3 | 7,307 |
| 4 | 7,385 |
| 5 | 12,409 |
| **Total** | **49,294** |


| Cluster | Training Records |
|---|---:|
| 0 | 9,162 |
| 1 | 9,238 |
| 2 | 9,139 |
| 3 | 9,091 |
| 4 | 9,224 |
| 5 | 15,395 |
| **Total** | **61,249** |


These counts represent the previously reported cluster distribution and should be checked against the final clustering run before submission.

The clustering results provide a way to group observations with similar operational settings.

The cluster identifiers are used for operating-condition analysis and are returned alongside model predictions.

They are not used as additional XGBoost input features in the current implementation.

## 4.9 Training and Validation Data Organization

The training data was divided at the engine level to reduce data leakage between training and validation observations.

The previously implemented split was:

| Partition | Number of Engines |
|---|---:|
| Training | 199 |
| Validation | 50 |
| Total | 249 |

All observations belonging to an individual engine were kept within the same partition.

This approach ensures that the validation data contains engines that were not used during model training.

The validation partition was used to evaluate the model's RUL prediction performance.

## 4.10 Test Dataset

The FD004 test dataset contains observations from 248 engines.

Unlike the training dataset, the test trajectories do not necessarily extend to the failure point.

The corresponding RUL label file provides one reference RUL value for each test engine.

The test dataset can therefore be used to evaluate the final model on unseen engine trajectories using the official test labels.

Test evaluation should be reported separately from the engine-wise validation results.

## 4.11 Summary

This chapter described the NASA C-MAPSS FD004 dataset and the preprocessing procedures used in the proposed predictive maintenance system.

The dataset contains 249 training engines, 248 test engines, three operational settings, and 21 sensor measurements.

A total of 24 features are used by the XGBoost regression model. The operational settings are also processed separately for K-Means operating-condition clustering.

The dataset is organized by engine, and an engine-wise training-validation split is used to reduce data leakage.

The prepared dataset provides the foundation for model development and experimental evaluation, which are discussed in the next chapter.

# CHAPTER 5: MODEL DEVELOPMENT AND IMPLEMENTATION

## 5.1 Introduction

This chapter describes the development and implementation of the proposed explainable predictive maintenance system.

The system combines three major machine learning and explainability components:

1. XGBoost regression for Remaining Useful Life prediction.
2. K-Means clustering for operating-condition identification.
3. SHAP-based explanations for understanding model predictions.

A Streamlit-based application provides an interface through which users can submit engine sensor data, obtain RUL predictions, identify operating-condition clusters, and inspect model explanations.

## 5.2 System Architecture

The proposed system consists of the following stages:

1. Input of engine operational settings and sensor measurements.
2. Input validation and feature preprocessing.
3. Operating-condition identification using K-Means.
4. RUL prediction using the trained XGBoost model.
5. Risk classification based on predicted RUL.
6. SHAP-based explanation of model predictions.
7. Visualization and presentation through the Streamlit dashboard.

The clustering and prediction components operate as separate parts of the system. K-Means identifies operating-condition groups, while XGBoost estimates Remaining Useful Life using the 24 selected input features.

## 5.3 XGBoost Regression Model

### 5.3.1 Overview

Extreme Gradient Boosting (XGBoost) is an ensemble learning algorithm based on gradient-boosted decision trees.

It builds a sequence of decision trees, where each subsequent tree attempts to improve the predictions made by the existing ensemble.

XGBoost is suitable for structured tabular data and can model nonlinear relationships between input variables and target values.

In this project, XGBoost is used as a regression model to estimate the Remaining Useful Life of an engine.

### 5.3.2 Model Input

The model receives 24 input features:

- Three operational settings.
- Twenty-one sensor measurements.

The input feature vector is represented as:

\[
X = [s_1,s_2,s_3,x_1,x_2,\ldots,x_{21}]
\]

where \(s_1,s_2,s_3\) represent operational settings and \(x_1\) to \(x_{21}\) represent sensor measurements.

### 5.3.3 Model Output

The model produces a continuous numerical value representing predicted Remaining Useful Life.

\[
\widehat{RUL}=f(X)
\]

where:

- \(X\) represents the input feature vector.
- \(f\) represents the trained XGBoost regression model.
- \(\widehat{RUL}\) represents the predicted Remaining Useful Life.

The predicted value is subsequently used by the application to assign a maintenance risk category.

### 5.3.4 Model Training

The XGBoost regression model was trained using the prepared FD004 training dataset.

The training process uses the 24 selected input features and their corresponding RUL target values.

An engine-wise training-validation split was used, with 199 engines allocated to training and 50 engines allocated to validation.

The validation partition was used to assess the generalization performance of the trained model.

The trained model was saved as an XGBoost model artifact for reuse during application inference.

## 5.4 Operating-Condition Identification Using K-Means

### 5.4.1 Overview

K-Means is an unsupervised machine learning algorithm that groups observations into clusters based on their feature similarity.

It assigns each observation to the nearest cluster centroid.

In this project, K-Means is applied to the three operational settings of the engine dataset.

### 5.4.2 Clustering Process

The operating-condition identification process consists of:

1. Extracting the three operational settings.
2. Scaling the settings using the fitted condition scaler.
3. Applying the trained K-Means clustering model.
4. Obtaining the cluster identifier for each observation.

The implemented clustering model uses six clusters.

### 5.4.3 Role of Clustering

The clustering component helps identify groups of observations with similar operating settings.

The assigned cluster identifier is returned alongside the RUL prediction.

It provides additional operational context for interpreting the prediction results.

Importantly, the cluster identifier is not currently passed as an input feature to the XGBoost model.

## 5.5 Model Explainability Using SHAP

### 5.5.1 Introduction

Machine learning models can produce predictions without clearly explaining how individual input features influenced their outputs.

Explainable Artificial Intelligence (XAI) techniques help make model behavior more interpretable.

This project uses SHAP (SHapley Additive exPlanations) to explain the predictions generated by the XGBoost model.

### 5.5.2 SHAP Method

SHAP is based on Shapley values from cooperative game theory.

It estimates the contribution of individual input features to a model prediction relative to a baseline prediction.

The explanation can be represented as:

\[
f(x)=\phi_0+\sum_{i=1}^{n}\phi_i
\]

where:

- \(f(x)\) is the model prediction.
- \(\phi_0\) is the baseline prediction.
- \(\phi_i\) is the contribution of feature \(i\).
- \(n\) is the number of input features.

Positive and negative SHAP contributions indicate the direction in which a feature moves the prediction relative to the baseline.

### 5.5.3 Global Feature Importance

Global SHAP feature importance is calculated using the mean absolute SHAP value across observations.

\[
I_i=\frac{1}{N}\sum_{j=1}^{N}|\phi_{ij}|
\]

where:

- \(I_i\) represents the global importance of feature \(i\).
- \(N\) represents the number of observations.
- \(\phi_{ij}\) represents the SHAP contribution of feature \(i\) for observation \(j\).

The previously obtained global feature-importance results indicated that sensors such as sensor_15, sensor_13, sensor_6, sensor_11, and sensor_4 had relatively high mean absolute SHAP values.

These results help identify which measurements have the greatest influence on model predictions across the evaluated observations.

### 5.5.4 Individual Prediction Explanations

The application also supports explanations for individual engine predictions.

The XGBoost model's native contribution prediction functionality is used to obtain feature-level contributions.

These contributions help users inspect how the input sensor measurements and operational settings influenced a particular RUL estimate.

SHAP explanations describe model behavior and feature contributions. They do not establish physical causation or prove that a particular sensor measurement directly causes engine failure.

## 5.6 Model Evaluation Metrics

The regression model is evaluated using standard regression metrics.

### 5.6.1 Mean Absolute Error

Mean Absolute Error (MAE) measures the average absolute difference between actual and predicted RUL values.

\[
MAE=\frac{1}{N}\sum_{i=1}^{N}|y_i-\hat{y}_i|
\]

A lower MAE indicates smaller average prediction errors.

### 5.6.2 Root Mean Squared Error

Root Mean Squared Error (RMSE) measures the square root of the average squared prediction errors.

\[
RMSE=\sqrt{\frac{1}{N}\sum_{i=1}^{N}(y_i-\hat{y}_i)^2}
\]

RMSE penalizes larger prediction errors more heavily than MAE.

### 5.6.3 Coefficient of Determination

The coefficient of determination, represented by \(R^2\), measures the proportion of variance in the target variable explained by the model.

\[
R^2=1-\frac{\sum_{i=1}^{N}(y_i-\hat{y}_i)^2}{\sum_{i=1}^{N}(y_i-\bar{y})^2}
\]

A higher \(R^2\) generally indicates a better fit to the evaluated data.

## 5.7 Model Performance

In a previously reported engine-wise validation experiment, the XGBoost model achieved the following results:

| Evaluation Metric | Reported Value |
|---|---:|
| MAE | 42.7315 |
| RMSE | 59.8285 |
| R² | 0.5450 |

These values represent the reported validation results for that experiment.

The final report should identify the exact model version and evaluation configuration associated with these metrics. They should not be presented as official test-set results unless separately calculated using the FD004 test labels.

## 5.8 Risk Classification

The application categorizes predicted RUL values into four maintenance risk levels.

The implemented thresholds are:

| Predicted RUL | Risk Category |
|---|---|
| 0–20 cycles | Critical |
| Above 20–50 cycles | High |
| Above 50–100 cycles | Moderate |
| Above 100 cycles | Low |

These categories provide a simple interpretation of predicted RUL values.

The thresholds are project-defined demonstration categories and should not be interpreted as validated aircraft maintenance limits or official safety standards.

## 5.9 Model Deployment and Application Integration

The trained model and preprocessing components are saved as reusable artifacts.

The application loads these artifacts during execution and uses them to process new engine observations.

The implementation separates prediction logic from the user interface.

The predictor module handles:

- Loading the trained XGBoost model.
- Loading the feature scaler.
- Loading the condition scaler.
- Loading the K-Means model.
- Validating input features.
- Generating RUL predictions.
- Identifying operating-condition clusters.

The Streamlit application handles user interaction, result presentation, risk classification, visualizations, and prediction explanations.

## 5.10 Summary

This chapter presented the model development and implementation process.

XGBoost was implemented as the primary regression model for RUL estimation. K-Means was implemented separately to identify operating-condition clusters using the three operational settings.

SHAP was integrated to provide global and individual prediction explanations.

The trained model and preprocessing artifacts were integrated into a Streamlit application to support manual and batch predictions.

The next chapter presents the application design, implementation details, and system functionality.

# CHAPTER 6: SYSTEM DESIGN AND STREAMLIT APPLICATION

## 6.1 Introduction

This chapter describes the design and implementation of the web-based predictive maintenance application developed for the proposed system.

The application is developed using Streamlit, a Python framework that enables the creation of interactive data science and machine learning applications.

The main purpose of the application is to provide an accessible interface through which users can submit engine sensor measurements, obtain Remaining Useful Life predictions, and understand the model's outputs.

The application integrates the trained XGBoost model, K-Means clustering model, and SHAP-based explanations into a single interface.

## 6.2 System Architecture

The application follows a modular architecture consisting of two primary components:

1. **Prediction module (`predictor.py`):** Responsible for loading model artifacts, validating input data, preprocessing features, generating RUL predictions, identifying operating-condition clusters, and calculating SHAP contributions.
2. **Application module (`app.py`):** Responsible for the user interface, input collection, result presentation, visualizations, risk classification, and CSV downloads.

The application follows this general workflow:

User Input → Input Validation → Feature Preprocessing → Model Prediction → Risk Classification → Explanation and Visualization → Results

The separation between the prediction module and application interface improves code organization and makes the system easier to maintain.

## 6.3 Application Interface

The application provides an interactive dashboard for users to access the predictive maintenance functionality.

The interface is designed to present predictions and supporting information in a clear and understandable format.

Its main functionality includes:

- Manual engine sensor input.
- Batch prediction through CSV file upload.
- Engine ID tracking.
- RUL prediction display.
- Maintenance risk classification.
- Operating-condition cluster identification.
- SHAP-based prediction explanations.
- Result visualization.
- CSV export of prediction results.

## 6.4 Manual Prediction

The manual prediction feature allows users to enter operational settings and sensor measurements for an individual engine observation.

The application collects the required 24 input features:

- Three operational settings.
- Twenty-one sensor measurements.

After receiving the input, the application passes the data to the prediction module.

The predictor validates and preprocesses the input before generating the RUL estimate using the trained XGBoost model.

The application then displays the predicted RUL, operating-condition cluster, and corresponding risk category.

This feature is useful for examining an individual engine observation without uploading a dataset.

## 6.5 Batch Prediction

The batch prediction feature enables users to upload a CSV file containing multiple engine observations.

The application processes the uploaded file and generates predictions for the available observations.

The batch processing workflow includes:

1. Uploading the CSV file.
2. Validating the required input columns.
3. Preparing the input features.
4. Generating RUL predictions.
5. Identifying operating-condition clusters.
6. Assigning maintenance risk categories.
7. Displaying the prediction results.

The batch prediction functionality makes it possible to analyze multiple observations in a single operation.

## 6.6 Engine ID Tracking

Engine ID tracking helps maintain the association between prediction results and their corresponding engine records.

For batch predictions, the application preserves the Engine ID column when it is available in the uploaded dataset.

For manual predictions, a descriptive identifier is assigned to the input record.

This feature improves result interpretation and makes it easier to identify individual records in the prediction output.

## 6.7 Maintenance Risk Classification

The application converts predicted RUL values into four risk categories.

The implemented classification thresholds are:

| Predicted RUL | Risk Category |
|---|---|
| 0–20 cycles | Critical |
| Above 20–50 cycles | High |
| Above 50–100 cycles | Moderate |
| Above 100 cycles | Low |

The risk category is displayed alongside the predicted RUL value.

This classification provides a simplified interpretation of the model output and helps users distinguish between different estimated remaining-life ranges.

These categories are project-defined thresholds and are not official maintenance or aviation safety standards.

## 6.8 Operating-Condition Cluster Display

The application displays the cluster identifier generated by the K-Means model.

The clustering component uses the three operational settings to identify an operating-condition group.

The cluster result is presented alongside the predicted RUL.

This provides additional information about the operating conditions associated with the input observation.

The cluster identifier is not used as an input feature by the current XGBoost prediction model.

## 6.9 SHAP-Based Explanation Interface

The application includes an explainability feature based on SHAP contributions.

For an individual prediction, the system calculates feature-level contributions using the native contribution functionality of the XGBoost model.

The resulting explanation helps users inspect how individual sensor measurements and operational settings influence the predicted RUL relative to the model's baseline.

The explanation interface supports greater transparency by showing the contribution of input features instead of presenting only a numerical prediction.

These contributions represent learned model behavior and should not be interpreted as proof of physical causation.

## 6.10 Data Visualization

The application presents prediction information through visual elements.

The implemented visualizations help users understand the distribution and characteristics of the generated predictions.

The dashboard includes a predicted RUL distribution visualization for examining the spread of RUL estimates across processed observations.

Visual summaries make it easier to identify patterns and compare prediction results.

## 6.11 CSV Export

The application provides an option to download prediction results as a CSV file.

The exported results can include:

- Engine ID.
- Predicted RUL.
- Operating-condition cluster.
- Risk category.

The exported file allows users to preserve the prediction output for further analysis, reporting, or external processing.

## 6.12 Technologies Used

The following technologies and libraries are used in the application:

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| XGBoost | RUL regression model |
| Scikit-learn | Data preprocessing and K-Means clustering |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| SHAP / XGBoost native contributions | Model explainability |
| Streamlit | Interactive web application |
| Matplotlib | Data visualization |

## 6.13 Application Execution

The application is executed locally using Streamlit.

The required Python dependencies are installed using the project's requirements file.

The application can be started from the project directory using:

```bash
pip install -r requirements.txt
streamlit run app.py
```

After execution, Streamlit makes the application available through a local web address in the browser.

The trained model and preprocessing artifacts must remain available in the expected project directory for successful prediction.

## 6.14 Summary

This chapter presented the system architecture and Streamlit application implementation.

The application integrates manual prediction, batch CSV processing, Engine ID tracking, maintenance risk classification, operating-condition identification, SHAP-based explanations, visualizations, and CSV export.

The modular implementation separates model prediction logic from the user interface.

The next chapter presents the experimental results, evaluation, and discussion of the proposed system.

# CHAPTER 7: EXPERIMENTAL RESULTS AND DISCUSSION

## 7.1 Introduction

This chapter presents the experimental results and observations obtained during the development and evaluation of the proposed predictive maintenance system.

The experiments were conducted using the NASA C-MAPSS FD004 dataset.

The evaluation focuses on the XGBoost-based Remaining Useful Life prediction model, operating-condition clustering, SHAP-based explainability, and the functionality of the Streamlit application.

The results are discussed in terms of model performance, prediction behavior, feature contributions, and practical application functionality.

## 7.2 Experimental Environment

The project was implemented using Python and its machine learning ecosystem.

The main technologies used during experimentation include:

| Component | Technology |
|---|---|
| Programming language | Python |
| Development environment | Google Colab and Visual Studio Code |
| Data processing | Pandas and NumPy |
| Regression model | XGBoost |
| Clustering | K-Means |
| Feature preprocessing | Scikit-learn |
| Explainability | SHAP / XGBoost native contributions |
| Web application | Streamlit |
| Dataset | NASA C-MAPSS FD004 |

The experiments involved data preprocessing, model training, validation, model artifact storage, and integration into the application.

## 7.3 Dataset Experimental Summary

The FD004 dataset contains multivariate engine operational and sensor measurements.

The dataset statistics obtained during preprocessing are summarized below.

| Dataset Component | Number of Records / Engines |
|---|---:|
| Training records | 61,249 |
| Training engines | 249 |
| Test records | 41,214 |
| Test engines | 248 |
| Test RUL labels | 248 |
| Input features used by the model | 24 |

The model uses three operational settings and twenty-one sensor measurements.

The training and validation split was performed at the engine level to reduce the risk of observations from the same engine appearing in both partitions.

The reported split consisted of 199 training engines and 50 validation engines.

## 7.4 XGBoost Model Evaluation

The XGBoost regression model was evaluated using the validation dataset.

The previously reported results are shown below.

| Evaluation Metric | Value |
|---|---:|
| Mean Absolute Error (MAE) | 42.7253 |
| Root Mean Squared Error (RMSE) | 59.8285 |
| Coefficient of Determination (R²) | 0.5450 |

### 7.4.1 Mean Absolute Error

The reported MAE of 42.7253 indicates that the average absolute difference between the actual and predicted RUL values was approximately 42.73 cycles in the evaluated validation experiment.

### 7.4.2 Root Mean Squared Error

The reported RMSE of 59.8285 indicates the magnitude of prediction error while assigning greater weight to larger errors.

The difference between RMSE and MAE suggests that larger prediction errors have an influence on the overall error measurement.

### 7.4.3 Coefficient of Determination

The reported R² value of 0.5450 indicates that the model explained approximately 54.5% of the variance in the validation target values under that evaluation setup.

These metrics describe the reported validation experiment. They should not be interpreted as official FD004 test-set performance.

## 7.5 Operating-Condition Clustering Results

K-Means clustering was implemented to identify operating-condition groups using the three operational settings.

The model uses six clusters to represent groups of observations with similar operating-setting characteristics.

The clustering component provides additional information about operating conditions and complements the RUL prediction output.

The cluster identifier is displayed with each prediction but is not currently included as an XGBoost input feature.

The cluster labels represent mathematical groups produced by the clustering algorithm. They do not automatically correspond to named physical operating modes.

## 7.6 SHAP Feature Importance Results

SHAP-based analysis was used to investigate the contribution of input features to the model predictions.

The previously obtained global feature-importance analysis identified the following features among the highest mean absolute SHAP contributors:

| Feature | Mean Absolute SHAP Value |
|---|---:|
| sensor_15 | 20.67 |
| sensor_13 | 19.45 |
| sensor_6 | 14.56 |
| sensor_11 | 12.99 |
| sensor_4 | 9.32 |

These values are from a previously reported feature-importance experiment.

The results indicate that these sensor measurements had relatively high influence on model predictions in that experiment.

The importance values should be recalculated using the exact final model and evaluation dataset before being treated as final submission results.

SHAP values explain the model's learned relationships and do not establish that the corresponding sensors physically cause engine degradation.

## 7.7 Application Prediction Testing

The trained model was integrated into the Streamlit application and tested using individual and batch input data.

### 7.7.1 Individual Prediction Test

A sample prediction test was previously performed through the predictor module.

The observed output was:

| Output | Result |
|---|---:|
| Predicted RUL | 260.619232 |
| Operating-condition cluster | 2 |

This demonstrates that the prediction pipeline was able to process an individual observation and return both the estimated RUL and cluster identifier.

The result is a software functionality test, not an independently verified estimate of actual engine life.

### 7.7.2 Batch Prediction Test

The batch prediction functionality was tested using a CSV file containing 248 observations.

The reported output statistics were:

| Batch Prediction Statistic | Value |
|---|---:|
| Number of observations | 248 |
| Mean predicted RUL | 103.963722 |
| Minimum predicted RUL | 0.438 |
| Maximum predicted RUL | 294.172 |

The application successfully generated predictions for the uploaded observations in the reported test.

These values describe the distribution of predictions generated by that particular input file. They are not evaluation metrics and do not independently demonstrate prediction accuracy.

## 7.8 Functional Testing of the Application

The main application functionalities were tested during implementation.

The following functionality was reported as working:

| Test Case | Expected Functionality | Reported Status |
|---|---|---|
| Model loading | Load trained model artifacts | Passed |
| Manual prediction | Generate an individual RUL estimate | Passed |
| Batch CSV upload | Accept and process CSV input | Passed |
| Engine ID tracking | Associate results with engine identifiers | Passed |
| Risk classification | Assign a category using RUL thresholds | Passed |
| Cluster identification | Return operating-condition cluster | Passed |
| SHAP explanation | Generate feature contributions | Passed |
| RUL visualization | Display prediction distribution | Passed |
| CSV export | Download prediction results | Passed |

These statuses reflect the implementation tests reported during development. A final submission should include screenshots or test evidence collected from the final application version.

## 7.9 Discussion

The experiments demonstrate the integration of regression, clustering, and explainability components into a predictive maintenance application.

The XGBoost model provides numerical RUL estimates from multivariate engine measurements.

The K-Means component adds operating-condition information by grouping observations according to their operational settings.

The SHAP component improves interpretability by showing the contribution of individual features to model predictions.

The Streamlit interface makes the system accessible through manual and batch input methods.

However, the reported validation metrics also indicate that prediction errors remain significant. The system should therefore be considered a research prototype rather than a production-ready aircraft engine maintenance solution.

Further evaluation is required to establish how well the model generalizes to unseen engines and whether its predictions are sufficiently reliable for operational use.

## 7.10 Limitations

The current implementation has several limitations:

1. The model is trained and evaluated using the NASA C-MAPSS FD004 simulated engine dataset.
2. The XGBoost model uses tabular observations rather than an explicit sequence-learning architecture.
3. K-Means clustering provides operating-condition groups but does not establish causal relationships.
4. SHAP explanations describe model contributions rather than physical causes of failure.
5. The risk categories are project-defined thresholds and are not validated maintenance standards.
6. The reported validation metrics do not establish performance on real aircraft engines.
7. Further robustness testing and external validation are required before real-world deployment.

## 7.11 Summary

This chapter presented the experimental results and discussion of the proposed predictive maintenance system.

The reported validation metrics were presented separately from individual and batch application prediction results.

The chapter also discussed operating-condition clustering, SHAP feature importance, application functionality, and the limitations of the current implementation.

The results demonstrate the feasibility of integrating RUL prediction, operating-condition identification, and model explainability into a single interactive application.

The next chapter presents the conclusion and future scope of the project.

# CHAPTER 8: CONCLUSION AND FUTURE SCOPE

## 8.1 Introduction

This chapter summarizes the work completed in the development of the proposed predictive maintenance system, discusses the major outcomes, and identifies possible directions for future improvement.

The project, titled **"Explainable Multivariate Time-Series AI for Early Equipment Failure Prediction Under Changing Operating Conditions,"** focuses on estimating the Remaining Useful Life of aircraft engine components using machine learning techniques.

The proposed system combines XGBoost regression, K-Means clustering, and SHAP-based explainability with an interactive Streamlit application.

## 8.2 Conclusion

Predictive maintenance is an important application of Artificial Intelligence and Machine Learning because it can help identify potential equipment degradation before complete system failure.

In this project, a predictive maintenance system was developed using the NASA C-MAPSS FD004 dataset.

The XGBoost regression model was implemented to estimate the Remaining Useful Life of an engine using three operational settings and twenty-one sensor measurements.

K-Means clustering was incorporated as a separate component to identify groups of observations with similar operating conditions.

SHAP-based explainability was integrated to provide insights into the contribution of individual input features to model predictions.

A Streamlit application was developed to make the system accessible through an interactive interface. It supports manual prediction, batch CSV processing, Engine ID tracking, risk classification, operating-condition identification, prediction explanations, visualizations, and CSV export.

The experimental results demonstrated that the developed system could integrate these components into a single working predictive maintenance prototype.

Although the reported validation results indicate that the model captures useful relationships between engine measurements and RUL, prediction errors remain significant. Therefore, the system should be treated as a research prototype and not as a replacement for certified aircraft engine maintenance procedures.

Overall, the project demonstrates the practical integration of machine learning, operating-condition clustering, explainable AI, and application development for predictive maintenance.

## 8.3 Major Contributions

The major contributions of this project are summarized below:

1. **Multivariate RUL Prediction:** Development of an XGBoost regression model using operational settings and sensor measurements to estimate engine Remaining Useful Life.

2. **Operating-Condition Identification:** Integration of K-Means clustering to group observations based on their operational settings.

3. **Explainable Predictions:** Integration of SHAP-based feature contributions to improve the interpretability of model outputs.

4. **Interactive Application:** Development of a Streamlit dashboard supporting individual and batch RUL prediction.

5. **Maintenance Risk Categorization:** Implementation of project-defined risk categories to make predicted RUL values easier to interpret.

6. **Modular Implementation:** Separation of prediction logic, preprocessing artifacts, and user-interface functionality to improve maintainability.

## 8.4 Limitations of the Proposed System

Despite the successful development of the prototype, certain limitations remain.

- The experiments rely on the NASA C-MAPSS FD004 simulated dataset.
- The current XGBoost implementation processes individual multivariate observations and does not explicitly learn temporal sequences using recurrent or transformer-based architectures.
- Operating-condition clustering is performed separately from the XGBoost prediction model.
- SHAP explanations describe model behavior and do not establish physical causality.
- The risk thresholds are illustrative project-defined categories rather than validated maintenance limits.
- Further evaluation on independent datasets and real-world operational data is necessary.

These limitations provide opportunities for further research and improvement.

## 8.5 Future Scope

Several improvements can be explored in future versions of the proposed system.

### 8.5.1 Advanced Time-Series Models

Future work can investigate temporal deep learning architectures such as Long Short-Term Memory networks, Temporal Convolutional Networks, and Transformer-based models.

These architectures may capture temporal dependencies across successive sensor measurements more explicitly than the current tabular XGBoost approach.

### 8.5.2 Adaptive Operating-Condition Modeling

The current implementation uses K-Means clustering to identify operating-condition groups.

Future research can investigate adaptive clustering and condition-aware modeling techniques that respond to changes in operating conditions over time.

### 8.5.3 Improved Prediction Accuracy

Further experimentation can explore hyperparameter optimization, feature selection, additional feature engineering, and alternative regression algorithms.

Model performance should also be evaluated through consistent engine-wise validation and independent test-set evaluation.

### 8.5.4 Advanced Explainable AI

Future versions can explore additional explainability methods, including SHAP summary plots, dependence analysis, and local explanation visualizations.

These methods may provide deeper insights into the relationship between sensor measurements and model predictions.

### 8.5.5 Real-Time Predictive Maintenance

The application can potentially be extended to process live sensor streams from industrial equipment.

Such an extension would require reliable data acquisition, real-time preprocessing, monitoring, and appropriate deployment infrastructure.

### 8.5.6 Model Deployment and Monitoring

Future work can investigate deployment through cloud infrastructure and containerized environments.

Model monitoring could also be introduced to identify data drift, prediction degradation, and changes in operating conditions.

### 8.5.7 External Validation

The model can be evaluated using additional predictive maintenance datasets and real-world equipment data.

External validation would help determine whether the learned relationships generalize beyond the NASA C-MAPSS FD004 dataset.

## 8.6 Final Remarks

The project demonstrates the development of an explainable machine learning-based predictive maintenance prototype for Remaining Useful Life estimation.

By integrating XGBoost regression, K-Means clustering, SHAP-based explanations, and a Streamlit application, the system provides a unified environment for generating and examining engine RUL predictions.

The work establishes a foundation for further research into condition-aware predictive maintenance and explainable machine learning systems.

Future improvements in temporal modeling, adaptive operating-condition analysis, external validation, and deployment could strengthen the reliability and practical applicability of the proposed approach.

# END OF REPORT

# REFERENCES

[1] A. Saxena, K. Goebel, D. Simon, and N. Eklund, "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation," in *Proceedings of the International Conference on Prognostics and Health Management*, 2008. DOI: https://doi.org/10.1109/PHM.2008.4711414

[2] T. Chen and C. Guestrin, "XGBoost: A Scalable Tree Boosting System," in *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, pp. 785–794, 2016. DOI: https://doi.org/10.1145/2939672.2939785

[3] S. M. Lundberg and S. I. Lee, "A Unified Approach to Interpreting Model Predictions," in *Advances in Neural Information Processing Systems*, vol. 30, 2017. Available at: https://proceedings.neurips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html

[4] NASA, "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation." NASA Open Data Portal. Available at: https://data.nasa.gov/dataset/damage-propagation-modeling-for-aircraft-engine-run-to-failure-simulation

[5] Scikit-learn Developers, "K-Means Clustering." Scikit-learn Documentation. Available at: https://scikit-learn.org/stable/modules/clustering.html#k-means

[6] XGBoost Developers, "XGBoost Documentation." Available at: https://xgboost.readthedocs.io/

[7] Streamlit, "Streamlit Documentation." Available at: https://docs.streamlit.io/

[8] SHAP Developers, "SHAP Documentation." Available at: https://shap.readthedocs.io/

---

# APPENDICES

## APPENDIX A: PROJECT DIRECTORY STRUCTURE

The project is organized into the following main files and directories:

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
└── report/
    └── Final_Year_Project_Report.md
```

The directory structure separates application code, prediction logic, model artifacts, dependencies, documentation, and the project report.

## APPENDIX B: MODEL INPUT FEATURES

The prediction model uses 24 input features.

### Operational Settings

1. setting_1
2. setting_2
3. setting_3

### Sensor Measurements

1. sensor_1
2. sensor_2
3. sensor_3
4. sensor_4
5. sensor_5
6. sensor_6
7. sensor_7
8. sensor_8
9. sensor_9
10. sensor_10
11. sensor_11
12. sensor_12
13. sensor_13
14. sensor_14
15. sensor_15
16. sensor_16
17. sensor_17
18. sensor_18
19. sensor_19
20. sensor_20
21. sensor_21

## APPENDIX C: APPLICATION SCREENSHOTS

Insert screenshots captured from the final working application.

### Figure C.1: Main Application Dashboard

[Insert screenshot of the main Streamlit dashboard here.]

### Figure C.2: Manual Prediction Interface

[Insert screenshot showing manual sensor input and the resulting RUL prediction.]

### Figure C.3: Batch Prediction Interface

[Insert screenshot showing CSV upload and batch prediction results.]

### Figure C.4: Prediction Results and Risk Categories

[Insert screenshot showing Engine ID, Predicted RUL, and Risk Category.]

### Figure C.5: SHAP Explanation

[Insert screenshot showing the feature contribution explanation for an individual prediction.]

### Figure C.6: RUL Distribution Visualization

[Insert screenshot showing the RUL prediction distribution.]

### Figure C.7: CSV Export

[Insert screenshot showing the prediction results and CSV download option.]

## APPENDIX D: MODEL ARTIFACTS

The application uses the following saved artifacts:

| Artifact | Purpose |
|---|---|
| xgboost_rul_model.json | Trained XGBoost regression model |
| condition_kmeans.pkl | Trained K-Means clustering model |
| condition_scaler.pkl | Preprocessing scaler for operational settings |
| feature_scaler.pkl | Feature preprocessing scaler |
| feature_columns.pkl | Stored model input feature order |

These artifacts allow the application to reuse the trained models and preprocessing components without retraining them every time the application starts.

## APPENDIX E: PROJECT TEAM

**Project Title:** Explainable Multivariate Time-Series AI for Early Equipment Failure Prediction Under Changing Operating Conditions

**Project Team Members:**

1. Pranjal Bajpai
2. Priyanshu Tiwari

**Department:** School of Computer Science and Engineering

**Institution:** Galgotias University

**Project Guide:** Mr. Amit Kumar

---

# END OF DOCUMENT