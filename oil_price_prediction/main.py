import os
import sys

# ===== STEP: WORKING DIRECTORY =====
# Ensure all relative paths resolve to this project folder
os.chdir(os.path.dirname(os.path.abspath(__file__)))

print("=" * 55)
print("   OIL PRICE PREDICTION SYSTEM — ML PIPELINE PROJECT")
print("=" * 55)


# ===== STEP: DATA LOADING =====
print("\n>>> [STEP 1] Data Loading")
from preprocess import load_data, preprocess, engineer_features

df_raw = load_data("data.csv")


# ===== STEP: DATA PREPROCESSING =====
print("\n>>> [STEP 2] Data Preprocessing")
df = preprocess(df_raw)


# ===== STEP: FEATURE ENGINEERING =====
print("\n>>> [STEP 3] Feature Engineering")
df = engineer_features(df, lag=1, window=5)


# ===== STEP: TRAIN-TEST SPLIT =====
print("\n>>> [STEP 4] Train-Test Split")
from train_model import split_data, build_pipeline, train_pipeline, evaluate_pipeline, predict_new, save_model

X_train, X_test, y_train, y_test = split_data(df, test_size=0.2)


# ===== STEP: ML PIPELINE =====
print("\n>>> [STEP 5 & 6] Building and Training ML Pipeline")
print("    Pipeline: StandardScaler --> GradientBoostingRegressor")
pipeline = build_pipeline()
pipeline = train_pipeline(pipeline, X_train, y_train)


# ===== STEP: MODEL EVALUATION =====
print("\n>>> [STEP 7] Model Evaluation")
y_pred, mse, rmse, r2 = evaluate_pipeline(pipeline, X_test, y_test)


# ===== STEP: VISUALIZATION =====
print(">>> [STEP 8] Generating Visualizations")
from visualize import plot_actual_vs_predicted, plot_full_price_history

n_test  = len(y_test)
df_test = df.iloc[-n_test:].reset_index(drop=True)

plot_actual_vs_predicted(df_test, y_test, y_pred, save_path="actual_vs_predicted.png")
plot_full_price_history(df, save_path="price_history.png")


# ===== STEP: FUTURE PRICE PREDICTION =====
print("\n>>> [STEP 9] Predicting Future Oil Price")
print("    Scenario: May 1, 2024 (prev=$85.54, moving_avg=$84.51)")
predict_new(
    pipeline,
    year=2024, month=5, day=1,
    prev_price=85.54,
    moving_avg=84.51
)

print("\n    Scenario: Dec 15, 2024 (prev=$72.00, moving_avg=$74.30)")
predict_new(
    pipeline,
    year=2024, month=12, day=15,
    prev_price=72.00,
    moving_avg=74.30
)


# ===== STEP: SAVE MODEL =====
save_model(pipeline, filepath="model.pkl")


print("\n" + "=" * 55)
print("  ALL STEPS COMPLETE.")
print("  Output files in oil_price_prediction/:")
print("    - processed_data.csv")
print("    - actual_vs_predicted.png")
print("    - price_history.png")
print("    - model.pkl")
print("=" * 55)
