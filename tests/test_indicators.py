import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.indicators import add_price_features, add_technical_indicators, add_time_features, build_feature_matrix


@pytest.fixture
def sample_df():
    n = 200
    rng = np.random.default_rng(42)
    ts = pd.date_range("2026-07-01", periods=n, freq="5min", tz="UTC")
    close = 4000 + np.cumsum(rng.normal(0, 1, n))
    high = close + rng.uniform(0.1, 1.0, n)
    low = close - rng.uniform(0.1, 1.0, n)
    open_ = close + rng.normal(0, 0.3, n)
    open_ = np.clip(open_, low, high)
    return pd.DataFrame({"timestamp": ts, "open": open_, "high": high, "low": low, "close": close})


@pytest.fixture
def cfg():
    return load_config()


def test_no_lookahead_price_features(sample_df):
    out1 = add_price_features(sample_df)
    mutated = sample_df.copy()
    mutated.loc[150, "close"] = mutated.loc[150, "close"] + 1000  # perturb a future row
    out2 = add_price_features(mutated)

    # all rows strictly before the mutated index must be unchanged
    pd.testing.assert_frame_equal(out1.loc[:149], out2.loc[:149])


def test_no_lookahead_technical_indicators(sample_df, cfg):
    out1 = add_technical_indicators(sample_df, cfg.features["indicators"])
    mutated = sample_df.copy()
    mutated.loc[150, "close"] = mutated.loc[150, "close"] + 1000
    out2 = add_technical_indicators(mutated, cfg.features["indicators"])

    pd.testing.assert_frame_equal(out1.loc[:149], out2.loc[:149])


def test_rsi_warmup_nan_count(sample_df, cfg):
    out = add_technical_indicators(sample_df, cfg.features["indicators"])
    rsi_col = "rsi_14"
    # ta's RSIIndicator (Wilder smoothing, window=14) warms up over window-1 rows
    n_nan = out[rsi_col].isna().sum()
    assert n_nan == 13


def test_sma_warmup_nan_count(sample_df, cfg):
    out = add_technical_indicators(sample_df, cfg.features["indicators"])
    assert out["sma_20"].isna().sum() == 19
    assert out["sma_50"].isna().sum() == 49


def test_time_features_cyclical_range(sample_df):
    out = add_time_features(sample_df, tz="UTC")
    assert out["hour_sin"].between(-1, 1).all()
    assert out["hour_cos"].between(-1, 1).all()
    assert out["dow_sin"].between(-1, 1).all()
    assert out["dow_cos"].between(-1, 1).all()
    assert set(out["session_asia"].unique()).issubset({0, 1})


def test_build_feature_matrix_runs(sample_df, cfg):
    out = build_feature_matrix(sample_df, cfg)
    assert len(out) == len(sample_df)
    assert "rsi_14" in out.columns
    assert "hour_sin" in out.columns
    assert "log_return_1" in out.columns
