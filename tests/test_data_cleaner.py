import pandas as pd

from src.data_cleaner import clean_ohlcv


def make_base_df(timestamps, opens=None, highs=None, lows=None, closes=None):
    n = len(timestamps)
    return pd.DataFrame({
        "timestamp": timestamps,
        "open": opens or [100.0] * n,
        "high": highs or [101.0] * n,
        "low": lows or [99.0] * n,
        "close": closes or [100.5] * n,
    })


def test_duplicate_timestamps_dropped():
    ts = pd.date_range("2026-07-13 10:00", periods=5, freq="5min", tz="UTC")  # Monday
    ts_with_dup = list(ts) + [ts[2]]
    df = make_base_df(ts_with_dup)
    cleaned, report = clean_ohlcv(df, as_of=pd.Timestamp("2026-07-13 11:00", tz="UTC"))
    assert report.n_duplicate_timestamps_dropped == 1
    assert cleaned["timestamp"].is_unique


def test_high_less_than_low_dropped():
    ts = pd.date_range("2026-07-13 10:00", periods=3, freq="5min", tz="UTC")
    df = make_base_df(ts, highs=[101.0, 98.0, 101.0], lows=[99.0, 99.0, 99.0])
    cleaned, report = clean_ohlcv(df, as_of=pd.Timestamp("2026-07-13 11:00", tz="UTC"))
    assert report.n_price_anomalies_dropped == 1
    assert len(cleaned) == 2


def test_weekend_gap_not_flagged():
    # Friday 21:55 UTC -> Sunday 22:00 UTC (weekend close), should not be flagged
    ts = [
        pd.Timestamp("2026-07-17 21:55", tz="UTC"),  # Friday
        pd.Timestamp("2026-07-19 22:00", tz="UTC"),  # Sunday
        pd.Timestamp("2026-07-19 22:05", tz="UTC"),
    ]
    df = make_base_df(ts)
    cleaned, report = clean_ohlcv(df, as_of=pd.Timestamp("2026-07-19 23:00", tz="UTC"))
    assert report.n_gaps_detected == 0


def test_midweek_gap_flagged():
    # Monday 10:00 -> Monday 10:20 (missing 3 bars mid-week), should be flagged
    ts = [
        pd.Timestamp("2026-07-13 10:00", tz="UTC"),
        pd.Timestamp("2026-07-13 10:20", tz="UTC"),
        pd.Timestamp("2026-07-13 10:25", tz="UTC"),
    ]
    df = make_base_df(ts)
    cleaned, report = clean_ohlcv(df, as_of=pd.Timestamp("2026-07-13 11:00", tz="UTC"))
    assert report.n_gaps_detected == 1
    assert report.gap_details[0]["expected_bars"] == 3


def test_still_forming_last_bar_dropped():
    ts = pd.date_range("2026-07-13 10:00", periods=3, freq="5min", tz="UTC")
    df = make_base_df(ts)
    # as_of is only 2 minutes after the last bar's open -> last bar (10:10-10:15) not yet closed
    cleaned, report = clean_ohlcv(df, as_of=pd.Timestamp("2026-07-13 10:12", tz="UTC"))
    assert len(cleaned) == 2
    assert cleaned["timestamp"].iloc[-1] == ts[1]


def test_closed_last_bar_kept():
    ts = pd.date_range("2026-07-13 10:00", periods=3, freq="5min", tz="UTC")
    df = make_base_df(ts)
    cleaned, report = clean_ohlcv(df, as_of=pd.Timestamp("2026-07-13 10:20", tz="UTC"))
    assert len(cleaned) == 3


def test_negative_price_dropped():
    ts = pd.date_range("2026-07-13 10:00", periods=3, freq="5min", tz="UTC")
    df = make_base_df(ts, opens=[100.0, -5.0, 100.0])
    cleaned, report = clean_ohlcv(df, as_of=pd.Timestamp("2026-07-13 11:00", tz="UTC"))
    assert report.n_price_anomalies_dropped == 1
