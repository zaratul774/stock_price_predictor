# Stock Price Predictor

A machine learning tool that uses XGBoost to predict next-day stock price direction (up/down) and next-day closing price. Includes a walk-forward backtest to evaluate historical accuracy on unseen data.

## Features

- **Dual prediction** — direction classification (up/down) and price regression
- **22 engineered features** — returns, moving averages, MACD, RSI, Bollinger Bands, volatility, volume indicators
- **Walk-forward backtest** — trains on expanding window, tests on unseen data, retrains every 20 days
- **Backtest charts** — actual vs predicted price, and direction accuracy bar chart saved as PNG
- **CLI interface** — no source code editing required
- **Test suite** — 30+ unit tests covering feature engineering, model training, evaluation, and backtesting

## Tech Stack

- **XGBoost** — gradient boosted trees for both classification and regression
- **scikit-learn** — preprocessing, metrics, and evaluation
- **yfinance** — live market data
- **pandas / numpy** — data manipulation and feature engineering
- **matplotlib** — backtest charts
- **pytest** — unit tests

## Installation

**1. Clone the repo**
```bash
git clone https://github.com/zaratul774/stock-price-predictor
cd stock-price-predictor
```

**2. Create a virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

## Usage

**Predict next day for a ticker**
```bash
python predictor.py --ticker AAPL --period 2y
```

**Run with backtest**
```bash
python predictor.py --ticker AAPL --period 2y --backtest
```

**Direction only**
```bash
python predictor.py --ticker TSLA --period 2y --mode classify
```

**Price prediction only**
```bash
python predictor.py --ticker MSFT --period 2y --mode regress
```

## Example Output

```
──────────────────────────────────────────────────
  AAPL — Next Day Prediction
──────────────────────────────────────────────────
  Current Close    : $198.15
  Predicted Close  : $200.43
  Predicted Change : ▲ 1.15%
  Direction        : UP
  Confidence       : 64.2%
──────────────────────────────────────────────────

──────────────────────────────────────────────────
  AAPL — Backtest Results
  Train: 352 days | Test: 151 days
──────────────────────────────────────────────────
  DIRECTION (Classification)
  Accuracy   : 56.3%
  Precision  : 58.1%
  Recall     : 61.4%
  F1 Score   : 59.7%
──────────────────────────────────────────────────
  PRICE (Regression)
  MAE        : $3.21
  RMSE       : $4.87
  R²         : 0.94
  MAPE       : 1.62%
──────────────────────────────────────────────────
```

## Features Used

| Category | Features |
|----------|----------|
| Returns | 1d, 5d, 10d returns, log return |
| Moving Averages | SMA 5/10/20/50 ratios, EMA 12/26 |
| Momentum | MACD, MACD signal, MACD histogram, RSI 14 |
| Volatility | Rolling std 5/10/20 days, Bollinger Band width/position |
| Volume | Volume change, volume/SMA ratio |
| Price ratios | High/Low ratio, Close/High, Close/Low |

## Important Note

Stock price prediction is inherently uncertain. Direction accuracy above 55% is generally considered meaningful for a model of this type. This tool is for educational and portfolio demonstration purposes — it is not financial advice.

## Running Tests

```bash
pytest tests/ -v
```

## Project Structure

```
stock-price-predictor/
├── predictor.py         # Feature engineering, model training, backtest, CLI
├── requirements.txt     # Dependencies
├── tests/
│   ├── __init__.py
│   └── test_predictor.py  # 30+ unit tests
├── outputs/             # Backtest charts saved here (auto-created)
└── README.md
```

## License

MIT