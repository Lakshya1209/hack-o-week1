import pandas as pd
import numpy as np
import joblib
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# ===== STEP: FEATURE COLUMNS DEFINITION =====

FEATURES = ["year", "month", "day", "price_lag1", "price_ma5"]
TARGET   = "price"


# ===== STEP: TRAIN-TEST SPLIT =====

def split_data(df, test_size=0.2):
    X = df[FEATURES].values
    y = df[TARGET].values

    # Time-series aware split: no shuffle to preserve order
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, shuffle=False
    )
    print(f"[SPLIT] Train size: {len(X_train)} | Test size: {len(X_test)}")
    return X_train, X_test, y_train, y_test


# ===== STEP: ML PIPELINE CONSTRUCTION =====

def build_pipeline():
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model",  GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            random_state=42
        ))
    ])
    return pipeline


# ===== STEP: MODEL TRAINING =====

def train_pipeline(pipeline, X_train, y_train):
    pipeline.fit(X_train, y_train)
    print("[TRAIN] Pipeline training complete.")
    return pipeline


# ===== STEP: MODEL EVALUATION =====

def evaluate_pipeline(pipeline, X_test, y_test):
    y_pred = pipeline.predict(X_test)

    mse  = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2   = r2_score(y_test, y_pred)

    print("\n" + "=" * 45)
    print("  MODEL EVALUATION RESULTS")
    print("=" * 45)
    print(f"  Mean Squared Error (MSE) : {mse:.4f}")
    print(f"  Root MSE         (RMSE)  : {rmse:.4f}")
    print(f"  R-squared        (R2)    : {r2:.4f}")
    print("=" * 45 + "\n")

    return y_pred, mse, rmse, r2


# ===== STEP: FUTURE PRICE PREDICTION =====

def predict_new(pipeline, year, month, day, prev_price, moving_avg):
    X_new = np.array([[year, month, day, prev_price, moving_avg]])
    prediction = pipeline.predict(X_new)[0]
    print(f"[PREDICT] Input  -> year={year}, month={month}, day={day}, "
          f"prev_price={prev_price}, moving_avg={moving_avg}")
    print(f"[PREDICT] Predicted Oil Price: ${prediction:.2f}")
    return prediction


# ===== STEP: SAVE MODEL =====

def save_model(pipeline, filepath="model.pkl"):
    joblib.dump(pipeline, filepath)
    print(f"[SAVE] Model saved to {filepath}")


if __name__ == "__main__":
    from preprocess import load_data, preprocess, engineer_features

    df = load_data("data.csv")
    df = preprocess(df)
    df = engineer_features(df)

    X_train, X_test, y_train, y_test = split_data(df)

    pipeline = build_pipeline()
    pipeline = train_pipeline(pipeline, X_train, y_train)

    y_pred, mse, rmse, r2 = evaluate_pipeline(pipeline, X_test, y_test)

    predict_new(pipeline, 2024, 5, 1, 85.54, 84.51)

    save_model(pipeline)
