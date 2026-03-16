"""
Tests for the Stock Price Predictor.
Uses synthetic DataFrames — no live network calls.
"""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path
from unittest.mock import patch

from predictor import (
    build_features,
    evaluate_classifier,
    evaluate_regressor,
    train_classifier,
    train_regressor,
    walk_forward_backtest,
    predict_next_day,
    FEATURE_COLS,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

def make_ohlcv(days: int = 300, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic OHLCV data."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start="2022-01-01", periods=days)

    close = 100 + np.cumsum(rng.normal(0, 1, days))
    close = np.maximum(close, 1.0)

    return pd.DataFrame({
        "Open":   close * rng.uniform(0.99, 1.01, days),
        "High":   close * rng.uniform(1.00, 1.02, days),
        "Low":    close * rng.uniform(0.98, 1.00, days),
        "Close":  close,
        "Volume": rng.integers(1_000_000, 10_000_000, days).astype(float),
    }, index=dates)


@pytest.fixture
def raw_df():
    return make_ohlcv()


@pytest.fixture
def feature_df(raw_df):
    return build_features(raw_df)


@pytest.fixture
def X_y_cls(feature_df):
    from sklearn.preprocessing import StandardScaler
    X = StandardScaler().fit_transform(feature_df[FEATURE_COLS].values)
    y = feature_df["Direction"].values
    return X, y


@pytest.fixture
def X_y_reg(feature_df):
    from sklearn.preprocessing import StandardScaler
    X = StandardScaler().fit_transform(feature_df[FEATURE_COLS].values)
    y = feature_df["Next_Close"].values
    return X, y


# ── build_features ────────────────────────────────────────────────────────────

class TestBuildFeatures:
    def test_returns_dataframe(self, raw_df):
        result = build_features(raw_df)
        assert isinstance(result, pd.DataFrame)

    def test_adds_all_feature_cols(self, raw_df):
        result = build_features(raw_df)
        for col in FEATURE_COLS:
            assert col in result.columns, f"Missing feature: {col}"

    def test_adds_direction_target(self, raw_df):
        result = build_features(raw_df)
        assert "Direction" in result.columns

    def test_adds_next_close_target(self, raw_df):
        result = build_features(raw_df)
        assert "Next_Close" in result.columns

    def test_direction_is_binary(self, raw_df):
        result = build_features(raw_df)
        assert set(result["Direction"].unique()).issubset({0, 1})

    def test_no_nan_in_features(self, raw_df):
        result = build_features(raw_df)
        assert not result[FEATURE_COLS].isna().any().any()

    def test_no_nan_in_targets(self, raw_df):
        result = build_features(raw_df)
        assert not result["Direction"].isna().any()
        assert not result["Next_Close"].isna().any()

    def test_fewer_rows_than_input(self, raw_df):
        """Rolling windows and target shift reduce row count."""
        result = build_features(raw_df)
        assert len(result) < len(raw_df)

    def test_rsi_between_0_and_100(self, raw_df):
        result = build_features(raw_df)
        assert result["RSI"].between(0, 100).all()


# ── evaluate_classifier ───────────────────────────────────────────────────────

class TestEvaluateClassifier:
    def test_returns_required_keys(self):
        y_true = np.array([1, 0, 1, 1, 0])
        y_pred = np.array([1, 0, 1, 0, 0])
        result = evaluate_classifier(y_true, y_pred)
        for key in ["accuracy", "precision", "recall", "f1"]:
            assert key in result

    def test_perfect_predictions(self):
        y = np.array([1, 0, 1, 0, 1])
        result = evaluate_classifier(y, y)
        assert result["accuracy"] == 1.0
        assert result["f1"] == 1.0

    def test_all_wrong_predictions(self):
        y_true = np.array([1, 1, 1, 1])
        y_pred = np.array([0, 0, 0, 0])
        result = evaluate_classifier(y_true, y_pred)
        assert result["accuracy"] == 0.0

    def test_values_between_0_and_1(self):
        y_true = np.array([1, 0, 1, 0, 1, 0])
        y_pred = np.array([1, 1, 0, 0, 1, 1])
        result = evaluate_classifier(y_true, y_pred)
        for val in result.values():
            assert 0.0 <= val <= 1.0


# ── evaluate_regressor ────────────────────────────────────────────────────────

class TestEvaluateRegressor:
    def test_returns_required_keys(self):
        y_true = np.array([100.0, 102.0, 98.0, 105.0])
        y_pred = np.array([101.0, 101.0, 99.0, 104.0])
        result = evaluate_regressor(y_true, y_pred)
        for key in ["mae", "rmse", "r2", "mape"]:
            assert key in result

    def test_perfect_predictions(self):
        y = np.array([100.0, 102.0, 98.0])
        result = evaluate_regressor(y, y)
        assert result["mae"] == 0.0
        assert result["rmse"] == 0.0
        assert result["r2"] == 1.0

    def test_mae_is_non_negative(self):
        y_true = np.array([100.0, 102.0, 98.0])
        y_pred = np.array([101.0, 100.0, 99.0])
        result = evaluate_regressor(y_true, y_pred)
        assert result["mae"] >= 0
        assert result["rmse"] >= 0


# ── train_classifier ──────────────────────────────────────────────────────────

class TestTrainClassifier:
    def test_returns_fitted_model(self, X_y_cls):
        X, y = X_y_cls
        model = train_classifier(X, y)
        assert hasattr(model, "predict")

    def test_predictions_are_binary(self, X_y_cls):
        X, y = X_y_cls
        model = train_classifier(X, y)
        preds = model.predict(X)
        assert set(preds).issubset({0, 1})

    def test_predict_proba_sums_to_1(self, X_y_cls):
        X, y = X_y_cls
        model = train_classifier(X, y)
        proba = model.predict_proba(X)
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-5)


# ── train_regressor ───────────────────────────────────────────────────────────

class TestTrainRegressor:
    def test_returns_fitted_model(self, X_y_reg):
        X, y = X_y_reg
        model = train_regressor(X, y)
        assert hasattr(model, "predict")

    def test_predictions_are_floats(self, X_y_reg):
        X, y = X_y_reg
        model = train_regressor(X, y)
        preds = model.predict(X)
        assert preds.dtype in [np.float32, np.float64]

    def test_predictions_are_positive(self, X_y_reg):
        """Stock prices should always be positive."""
        X, y = X_y_reg
        model = train_regressor(X, y)
        preds = model.predict(X)
        assert (preds > 0).all()


# ── walk_forward_backtest ─────────────────────────────────────────────────────

class TestWalkForwardBacktest:
    def test_returns_required_keys(self, feature_df):
        result = walk_forward_backtest(feature_df)
        for key in ["classification", "regression", "predictions", "train_size", "test_size"]:
            assert key in result

    def test_classification_metrics_present(self, feature_df):
        result = walk_forward_backtest(feature_df)
        for key in ["accuracy", "precision", "recall", "f1"]:
            assert key in result["classification"]

    def test_regression_metrics_present(self, feature_df):
        result = walk_forward_backtest(feature_df)
        for key in ["mae", "rmse", "r2", "mape"]:
            assert key in result["regression"]

    def test_predictions_df_has_required_cols(self, feature_df):
        result = walk_forward_backtest(feature_df)
        preds = result["predictions"]
        for col in ["Actual_Close", "Predicted_Close", "Actual_Direction", "Predicted_Direction"]:
            assert col in preds.columns

    def test_accuracy_between_0_and_1(self, feature_df):
        result = walk_forward_backtest(feature_df)
        acc = result["classification"]["accuracy"]
        assert 0.0 <= acc <= 1.0

    def test_test_size_less_than_total(self, feature_df):
        result = walk_forward_backtest(feature_df)
        assert result["test_size"] < len(feature_df)


# ── predict_next_day ──────────────────────────────────────────────────────────

class TestPredictNextDay:
    def test_returns_required_keys(self, feature_df):
        result = predict_next_day(feature_df)
        for key in ["current_close", "predicted_close", "predicted_change_pct",
                    "direction", "confidence"]:
            assert key in result

    def test_direction_is_up_or_down(self, feature_df):
        result = predict_next_day(feature_df)
        assert result["direction"] in ("UP", "DOWN")

    def test_confidence_between_0_and_100(self, feature_df):
        result = predict_next_day(feature_df)
        assert 0.0 <= result["confidence"] <= 100.0

    def test_predicted_close_is_positive(self, feature_df):
        result = predict_next_day(feature_df)
        assert result["predicted_close"] > 0

    def test_current_close_matches_last_row(self, feature_df):
        result = predict_next_day(feature_df)
        expected = round(float(feature_df["Close"].iloc[-1]), 2)
        assert result["current_close"] == expected