"""
Stock Price Predictor
Uses XGBoost to predict next-day stock price direction (classification)
and next-day closing price (regression). Includes a walk-forward backtest
to evaluate historical accuracy.

Usage:
    python predictor.py --ticker AAPL --period 2y
    python predictor.py --ticker TSLA --period 2y --mode classify
    python predictor.py --ticker MSFT --period 2y --mode regress
    python predictor.py --ticker AAPL --period 2y --backtest
"""

import argparse
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from xgboost import XGBClassifier, XGBRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    mean_absolute_error, mean_squared_error, r2_score
)

warnings.filterwarnings("ignore")

# ── Logging ───────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


# ── Data ──────────────────────────────────────────────────────────────────────

def fetch_data(ticker: str, period: str) -> pd.DataFrame:
    """Fetch historical OHLCV data from Yahoo Finance."""
    logger.info(f"[{ticker}] Fetching {period} of data ...")
    df = yf.download(ticker, period=period, progress=False, auto_adjust=True)

    if df.empty:
        raise ValueError(f"No data returned for {ticker}.")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    logger.info(f"[{ticker}] {len(df)} trading days loaded.")
    return df


# ── Feature engineering ───────────────────────────────────────────────────────

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineer technical features from OHLCV data.

    Features:
        Price-based   : returns, log returns, price ratios
        Moving avgs   : SMA 5/10/20/50, EMA 12/26
        Momentum      : RSI 14, MACD, signal line
        Volatility    : rolling std 5/10/20 days
        Volume        : volume change, volume MA ratio
        Targets       : Direction (1=up, 0=down), Next_Close
    """
    df = df.copy()
    close  = df["Close"]
    volume = df["Volume"]

    # ── Returns ──
    df["Return_1d"]  = close.pct_change()
    df["Return_5d"]  = close.pct_change(5)
    df["Return_10d"] = close.pct_change(10)
    df["Log_Return"] = np.log(close / close.shift(1))

    # ── Moving averages ──
    for w in [5, 10, 20, 50]:
        df[f"SMA_{w}"] = close.rolling(w).mean()
        df[f"Price_SMA_{w}_ratio"] = close / df[f"SMA_{w}"]

    df["EMA_12"] = close.ewm(span=12, adjust=False).mean()
    df["EMA_26"] = close.ewm(span=26, adjust=False).mean()

    # ── MACD ──
    df["MACD"]        = df["EMA_12"] - df["EMA_26"]
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_Hist"]   = df["MACD"] - df["MACD_Signal"]

    # ── RSI ──
    delta = close.diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    rs    = gain / loss.replace(0, np.nan)
    df["RSI"] = 100 - (100 / (1 + rs))

    # ── Volatility ──
    for w in [5, 10, 20]:
        df[f"Volatility_{w}d"] = df["Return_1d"].rolling(w).std()

    # ── Bollinger bands ──
    sma_20 = close.rolling(20).mean()
    std_20 = close.rolling(20).std()
    df["BB_Upper"] = sma_20 + 2 * std_20
    df["BB_Lower"] = sma_20 - 2 * std_20
    df["BB_Width"] = (df["BB_Upper"] - df["BB_Lower"]) / sma_20
    df["BB_Position"] = (close - df["BB_Lower"]) / (df["BB_Upper"] - df["BB_Lower"])

    # ── Volume ──
    df["Volume_Change"]   = volume.pct_change()
    df["Volume_SMA_10"]   = volume.rolling(10).mean()
    df["Volume_SMA_ratio"] = volume / df["Volume_SMA_10"]

    # ── High/Low features ──
    df["High_Low_ratio"] = df["High"] / df["Low"]
    df["Close_High_ratio"] = close / df["High"]
    df["Close_Low_ratio"]  = close / df["Low"]

    # ── Targets ──
    df["Next_Close"]  = close.shift(-1)                    # Regression target
    df["Direction"]   = (df["Next_Close"] > close).astype(int)  # Classification target

    # Drop rows with NaN (from rolling windows and targets)
    df = df.dropna()

    return df


FEATURE_COLS = [
    "Return_1d", "Return_5d", "Return_10d", "Log_Return",
    "Price_SMA_5_ratio", "Price_SMA_10_ratio", "Price_SMA_20_ratio", "Price_SMA_50_ratio",
    "MACD", "MACD_Signal", "MACD_Hist",
    "RSI",
    "Volatility_5d", "Volatility_10d", "Volatility_20d",
    "BB_Width", "BB_Position",
    "Volume_Change", "Volume_SMA_ratio",
    "High_Low_ratio", "Close_High_ratio", "Close_Low_ratio",
]


# ── Model training ────────────────────────────────────────────────────────────

def train_classifier(X_train: np.ndarray, y_train: np.ndarray) -> XGBClassifier:
    """Train XGBoost direction classifier."""
    model = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=42,
        verbosity=0,
    )
    model.fit(X_train, y_train)
    return model


def train_regressor(X_train: np.ndarray, y_train: np.ndarray) -> XGBRegressor:
    """Train XGBoost price regressor."""
    model = XGBRegressor(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbosity=0,
    )
    model.fit(X_train, y_train)
    return model


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate_classifier(y_true, y_pred) -> dict:
    """Compute classification metrics."""
    return {
        "accuracy":  round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall":    round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1":        round(f1_score(y_true, y_pred, zero_division=0), 4),
    }


def evaluate_regressor(y_true, y_pred) -> dict:
    """Compute regression metrics."""
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred) ** 0.5
    r2   = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100

    return {
        "mae":  round(mae, 4),
        "rmse": round(rmse, 4),
        "r2":   round(r2, 4),
        "mape": round(mape, 4),
    }


# ── Walk-forward backtest ─────────────────────────────────────────────────────

def walk_forward_backtest(df: pd.DataFrame, train_size: float = 0.7) -> dict:
    """
    Walk-forward backtest.

    Trains on the first `train_size` fraction of data, then makes
    predictions one step at a time on the remaining data, retraining
    every 20 days with the expanded window.

    Returns:
        Dict with classification and regression results and predictions DataFrame
    """
    logger.info("Running walk-forward backtest ...")

    X = df[FEATURE_COLS].values
    y_cls = df["Direction"].values
    y_reg = df["Next_Close"].values

    scaler = StandardScaler()

    n = len(df)
    initial_train = int(n * train_size)
    step = 20  # Retrain every 20 trading days

    cls_preds, cls_actuals = [], []
    reg_preds, reg_actuals = [], []
    dates = []

    for start in range(initial_train, n - 1, step):
        end = min(start + step, n - 1)

        X_train = X[:start]
        y_cls_train = y_cls[:start]
        y_reg_train = y_reg[:start]

        X_test = X[start:end]
        y_cls_test = y_cls[start:end]
        y_reg_test = y_reg[start:end]

        # Scale
        scaler.fit(X_train)
        X_train_scaled = scaler.transform(X_train)
        X_test_scaled  = scaler.transform(X_test)

        # Train and predict
        cls_model = train_classifier(X_train_scaled, y_cls_train)
        reg_model = train_regressor(X_train_scaled, y_reg_train)

        cls_preds.extend(cls_model.predict(X_test_scaled))
        cls_actuals.extend(y_cls_test)
        reg_preds.extend(reg_model.predict(X_test_scaled))
        reg_actuals.extend(y_reg_test)
        dates.extend(df.index[start:end])

    cls_metrics = evaluate_classifier(np.array(cls_actuals), np.array(cls_preds))
    reg_metrics = evaluate_regressor(np.array(reg_actuals), np.array(reg_preds))

    predictions_df = pd.DataFrame({
        "Date":           dates,
        "Actual_Close":   reg_actuals,
        "Predicted_Close": reg_preds,
        "Actual_Direction":    cls_actuals,
        "Predicted_Direction": cls_preds,
    }).set_index("Date")

    return {
        "classification": cls_metrics,
        "regression":     reg_metrics,
        "predictions":    predictions_df,
        "train_size":     initial_train,
        "test_size":      len(cls_actuals),
    }


# ── Single prediction ─────────────────────────────────────────────────────────

def predict_next_day(df: pd.DataFrame) -> dict:
    """
    Train on all available data and predict the next trading day.

    Returns:
        Dict with direction prediction and price prediction
    """
    logger.info("Training final model on full dataset ...")

    X = df[FEATURE_COLS].values
    y_cls = df["Direction"].values
    y_reg = df["Next_Close"].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    cls_model = train_classifier(X_scaled, y_cls)
    reg_model = train_regressor(X_scaled, y_reg)

    # Predict on the last row (most recent day)
    X_last = X_scaled[-1].reshape(1, -1)
    direction = int(cls_model.predict(X_last)[0])
    price     = float(reg_model.predict(X_last)[0])
    prob      = float(cls_model.predict_proba(X_last)[0][direction])

    current_close = float(df["Close"].iloc[-1])
    change_pct    = ((price - current_close) / current_close) * 100

    return {
        "current_close":   round(current_close, 2),
        "predicted_close": round(price, 2),
        "predicted_change_pct": round(change_pct, 2),
        "direction":       "UP" if direction == 1 else "DOWN",
        "confidence":      round(prob * 100, 1),
    }


# ── Printing ──────────────────────────────────────────────────────────────────

def print_prediction(ticker: str, prediction: dict):
    """Print next-day prediction to terminal."""
    arrow  = "▲" if prediction["direction"] == "UP" else "▼"
    color  = "\033[92m" if prediction["direction"] == "UP" else "\033[91m"
    reset  = "\033[0m"

    print(f"\n{'─' * 50}")
    print(f"  {ticker} — Next Day Prediction")
    print(f"{'─' * 50}")
    print(f"  Current Close    : ${prediction['current_close']}")
    print(f"  Predicted Close  : ${prediction['predicted_close']}")
    print(f"  Predicted Change : {color}{arrow} {prediction['predicted_change_pct']}%{reset}")
    print(f"  Direction        : {color}{prediction['direction']}{reset}")
    print(f"  Confidence       : {prediction['confidence']}%")
    print(f"{'─' * 50}\n")


def print_backtest_results(ticker: str, results: dict):
    """Print backtest results to terminal."""
    cls = results["classification"]
    reg = results["regression"]

    print(f"\n{'─' * 50}")
    print(f"  {ticker} — Backtest Results")
    print(f"  Train: {results['train_size']} days | Test: {results['test_size']} days")
    print(f"{'─' * 50}")
    print(f"  DIRECTION (Classification)")
    print(f"  Accuracy   : {cls['accuracy'] * 100:.1f}%")
    print(f"  Precision  : {cls['precision'] * 100:.1f}%")
    print(f"  Recall     : {cls['recall'] * 100:.1f}%")
    print(f"  F1 Score   : {cls['f1'] * 100:.1f}%")
    print(f"{'─' * 50}")
    print(f"  PRICE (Regression)")
    print(f"  MAE        : ${reg['mae']}")
    print(f"  RMSE       : ${reg['rmse']}")
    print(f"  R²         : {reg['r2']}")
    print(f"  MAPE       : {reg['mape']}%")
    print(f"{'─' * 50}\n")


# ── Charts ────────────────────────────────────────────────────────────────────

def plot_backtest(ticker: str, results: dict, df: pd.DataFrame):
    """Save backtest charts to the outputs folder."""
    preds = results["predictions"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
    fig.suptitle(f"{ticker} — Backtest Results", fontsize=14, fontweight="bold")

    # ── Price prediction chart ──
    ax1.plot(preds.index, preds["Actual_Close"],    label="Actual",    color="#2196F3", linewidth=1.5)
    ax1.plot(preds.index, preds["Predicted_Close"], label="Predicted", color="#FF9800", linewidth=1, linestyle="--")
    ax1.set_title("Actual vs Predicted Close Price")
    ax1.set_ylabel("Price (USD)")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))

    # ── Direction accuracy chart ──
    correct = preds["Actual_Direction"] == preds["Predicted_Direction"]
    colors = ["#4CAF50" if c else "#F44336" for c in correct]
    heights = [1 if c else -1 for c in correct]
    ax2.bar(preds.index, heights, color=colors, alpha=0.7, width=2)
    ax2.set_title("Direction Prediction — Green=Correct, Red=Wrong")
    ax2.set_ylabel("Correct (+1) / Wrong (-1)")
    ax2.set_ylim(-1.5, 1.5)
    ax2.grid(True, alpha=0.3)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))

    fig.autofmt_xdate()
    plt.tight_layout()

    output_path = OUTPUT_DIR / f"{ticker}_backtest.png"
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Chart saved: {output_path}")
    print(f" Chart saved: {output_path}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stock Price Predictor using XGBoost",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python predictor.py --ticker AAPL --period 2y
  python predictor.py --ticker TSLA --period 2y --backtest
  python predictor.py --ticker MSFT --period 3y --mode classify
  python predictor.py --ticker NVDA --period 2y --mode regress
        """
    )

    parser.add_argument("--ticker", required=True, metavar="TICKER",
                        help="Stock ticker symbol e.g. AAPL")
    parser.add_argument("--period", default="2y",
                        choices=["1y", "2y", "3y", "5y"],
                        help="Historical data period (default: 2y)")
    parser.add_argument("--mode", default="both",
                        choices=["classify", "regress", "both"],
                        help="Prediction mode (default: both)")
    parser.add_argument("--backtest", action="store_true",
                        help="Run walk-forward backtest and show accuracy")

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    ticker = args.ticker.upper()

    # Fetch and engineer features
    raw_df = fetch_data(ticker, args.period)
    df     = build_features(raw_df)

    logger.info(f"[{ticker}] {len(df)} rows after feature engineering.")
    logger.info(f"[{ticker}] {len(FEATURE_COLS)} features built.")

    # Next-day prediction
    prediction = predict_next_day(df)
    print_prediction(ticker, prediction)

    # Backtest
    if args.backtest:
        results = walk_forward_backtest(df)
        print_backtest_results(ticker, results)
        plot_backtest(ticker, results, df)


if __name__ == "__main__":
    main()