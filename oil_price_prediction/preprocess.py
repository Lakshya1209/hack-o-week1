import pandas as pd
import numpy as np

# ===== STEP: DATA LOADING =====

def load_data(filepath="data.csv"):
    df = pd.read_csv(filepath)
    print(f"[LOAD] Raw rows: {len(df)}")
    return df


# ===== STEP: DATA PREPROCESSING =====

def preprocess(df):
    # Convert date column to datetime
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    # Drop rows where date could not be parsed
    df.dropna(subset=["date"], inplace=True)

    # Sort chronologically
    df.sort_values("date", inplace=True)
    df.reset_index(drop=True, inplace=True)

    # Convert price to numeric, coerce bad entries
    df["price"] = pd.to_numeric(df["price"], errors="coerce")

    # Fill missing prices using forward fill, then backward fill
    df["price"] = df["price"].ffill().bfill()

    # Extract numeric date features
    df["year"]  = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day"]   = df["date"].dt.day

    print(f"[PREPROCESS] Rows after cleaning: {len(df)}")
    print(f"[PREPROCESS] Missing prices remaining: {df['price'].isna().sum()}")
    return df


# ===== STEP: FEATURE ENGINEERING =====

def engineer_features(df, lag=1, window=5):
    # Lag feature: previous day's price
    df[f"price_lag{lag}"] = df["price"].shift(lag)

    # Rolling moving average
    df[f"price_ma{window}"] = df["price"].shift(1).rolling(window=window).mean()

    # Drop rows where lag/rolling values are NaN (start of series)
    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)

    print(f"[FEATURES] Engineered features: price_lag{lag}, price_ma{window}")
    print(f"[FEATURES] Dataset size after feature engineering: {len(df)}")
    return df


# ===== STEP: EXPORT =====

def save_processed(df, filepath="processed_data.csv"):
    df.to_csv(filepath, index=False)
    print(f"[SAVE] Processed data saved to {filepath}")


if __name__ == "__main__":
    df = load_data("data.csv")
    df = preprocess(df)
    df = engineer_features(df)
    save_processed(df, "processed_data.csv")
    print(df.head(10))
