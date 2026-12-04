
import pandas as pd
import predictor

file_path = r"C:\Users\TARUN\Downloads\app_test_sample.csv"

df = pd.read_csv(file_path)

print("Input shape:", df.shape)

results = predictor.predict_rul(df)

print("\n===== BATCH PREDICTION RESULTS =====")
print(results.head(10))

print("\nTotal predictions:", len(results))
print("Missing predictions:", results["Predicted_RUL"].isnull().sum())
print("\nPrediction summary:")
print(results["Predicted_RUL"].describe())

results.to_csv("batch_predictions.csv", index=False)

print("\nBatch predictions saved successfully!")
