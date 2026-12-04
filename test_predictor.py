
import predictor
import pandas as pd

# Create one test input containing all 24 required features
sample_data = pd.DataFrame([
    {feature: 0.0 for feature in predictor.feature_columns}
])

# Run RUL prediction
result = predictor.predict_rul(sample_data)

print("\n===== RUL PREDICTION TEST =====")
print(result)

# Run SHAP explanation
explanation = predictor.explain_prediction(
    sample_data,
    top_n=5
)

print("\n===== SHAP EXPLANATION TEST =====")
print(explanation)

print("\nPrediction and SHAP tests executed successfully!")
