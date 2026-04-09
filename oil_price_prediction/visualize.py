import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# ===== STEP: VISUALIZATION =====

def plot_actual_vs_predicted(df_test, y_test, y_pred, save_path="actual_vs_predicted.png"):
    """Plot actual oil prices vs model predictions on the test set."""

    fig, axes = plt.subplots(2, 1, figsize=(14, 9))
    fig.suptitle(
        "Oil Price Prediction — Actual vs Predicted",
        fontsize=15,
        fontweight="bold",
        color="#1a1a2e"
    )

    # --- Plot 1: Actual vs Predicted line chart ---
    ax1 = axes[0]
    x_range = range(len(y_test))

    ax1.plot(x_range, y_test,  color="#0d6efd", linewidth=2,   label="Actual Price",    zorder=3)
    ax1.plot(x_range, y_pred,  color="#e63946", linewidth=2,   linestyle="--",
             label="Predicted Price", zorder=3)
    ax1.fill_between(x_range, y_test, y_pred, alpha=0.08, color="#6c757d")
    ax1.set_title("Test Set: Actual vs Predicted Oil Price (USD/barrel)", fontsize=12)
    ax1.set_xlabel("Test Sample Index")
    ax1.set_ylabel("Price (USD)")
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3, linestyle="--")
    ax1.set_facecolor("#f8f9fa")

    # --- Plot 2: Residuals (error) bar plot ---
    ax2 = axes[1]
    residuals = y_test - y_pred
    colors    = ["#2dc653" if r >= 0 else "#e63946" for r in residuals]
    ax2.bar(x_range, residuals, color=colors, alpha=0.75, width=0.8)
    ax2.axhline(0, color="black", linewidth=1.0, linestyle="-")
    ax2.set_title("Prediction Residuals (Actual - Predicted)", fontsize=12)
    ax2.set_xlabel("Test Sample Index")
    ax2.set_ylabel("Residual (USD)")
    ax2.grid(True, alpha=0.3, linestyle="--", axis="y")
    ax2.set_facecolor("#f8f9fa")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[VIZ] Chart saved to {save_path}")


def plot_full_price_history(df, y_pred_full=None, save_path="price_history.png"):
    """Plot the full historical price series with optional predicted overlay."""

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(df["date"], df["price"], color="#0d6efd", linewidth=1.5, label="Historical Price")

    ax.set_title("WTI-Style Oil Price History (2015–2024)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Price (USD/barrel)")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    plt.xticks(rotation=30)
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.set_facecolor("#f8f9fa")
    ax.legend(fontsize=10)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[VIZ] History chart saved to {save_path}")


if __name__ == "__main__":
    from preprocess import load_data, preprocess, engineer_features
    from train_model import (
        split_data, build_pipeline, train_pipeline, evaluate_pipeline, FEATURES
    )

    df = load_data("data.csv")
    df = preprocess(df)
    df = engineer_features(df)

    X_train, X_test, y_train, y_test = split_data(df)
    pipeline = build_pipeline()
    pipeline = train_pipeline(pipeline, X_train, y_train)
    y_pred, _, _, _ = evaluate_pipeline(pipeline, X_test, y_test)

    n_test = len(y_test)
    df_test = df.iloc[-n_test:].reset_index(drop=True)

    plot_actual_vs_predicted(df_test, y_test, y_pred)
    plot_full_price_history(df)
