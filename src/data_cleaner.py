"""Data quality checks and cleaning for raw OHLCV data.

Never fabricates or interpolates missing bars — gaps are detected and reported,
not filled. Only closed bars are ever kept (the still-forming last bar is dropped).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

EXPECTED_BAR_INTERVAL = pd.Timedelta(minutes=5)


@dataclass
class CleaningReport:
    n_input_rows: int
    n_output_rows: int
    n_duplicate_timestamps_dropped: int
    n_price_anomalies_dropped: int
    n_gaps_detected: int
    gap_details: list[dict] = field(default_factory=list)
    timezone: str = "UTC"


def is_within_trading_session(ts: pd.Timestamp) -> bool:
    """Gold (XAUUSD via most feeds) trades roughly Sun 22:00 UTC - Fri 22:00 UTC.
    Returns False for the weekend closure window, used to distinguish expected
    vs. anomalous gaps. Does not account for holidays."""
    dow = ts.dayofweek  # Mon=0 .. Sun=6
    if dow == 5:  # Saturday: always closed
        return False
    if dow == 6 and ts.hour < 22:  # Sunday before 22:00 UTC: closed
        return False
    if dow == 4 and ts.hour >= 22:  # Friday 22:00 UTC onward: closed
        return False
    return True


def clean_ohlcv(df: pd.DataFrame, cfg=None, as_of: pd.Timestamp | None = None) -> tuple[pd.DataFrame, CleaningReport]:
    n_input = len(df)
    out = df.copy()

    # 1. Ensure UTC tz-aware timestamps.
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)

    # 2. Drop exact duplicate timestamps (keep first).
    n_before = len(out)
    out = out.drop_duplicates(subset="timestamp", keep="first")
    n_duplicates_dropped = n_before - len(out)

    # 3. Sort ascending; assert monotonic after sort.
    out = out.sort_values("timestamp").reset_index(drop=True)
    assert out["timestamp"].is_monotonic_increasing

    # 4. OHLC sanity checks.
    n_before = len(out)
    price_cols = ["open", "high", "low", "close"]
    valid = (
        (out[price_cols] > 0).all(axis=1)
        & (out["high"] >= out["low"])
        & (out["open"] >= out["low"]) & (out["open"] <= out["high"])
        & (out["close"] >= out["low"]) & (out["close"] <= out["high"])
    )
    out = out[valid].reset_index(drop=True)
    n_price_anomalies_dropped = n_before - len(out)

    # 5. Gap detection: flag gaps inside the trading week > 2x expected interval.
    gap_details: list[dict] = []
    diffs = out["timestamp"].diff()
    for i in range(1, len(out)):
        gap = diffs.iloc[i]
        if gap > EXPECTED_BAR_INTERVAL:
            prev_ts = out["timestamp"].iloc[i - 1]
            curr_ts = out["timestamp"].iloc[i]
            # Skip gaps fully explained by weekend closure.
            if not is_within_trading_session(prev_ts + EXPECTED_BAR_INTERVAL):
                continue
            if gap > 2 * EXPECTED_BAR_INTERVAL:
                expected_bars = int(gap / EXPECTED_BAR_INTERVAL) - 1
                gap_details.append({
                    "start": str(prev_ts),
                    "end": str(curr_ts),
                    "expected_bars": expected_bars,
                    "actual_bars": 0,
                })

    # 6. Drop still-forming last bar (its close time would be in the future relative to as_of).
    if as_of is None:
        as_of = pd.Timestamp.utcnow()
    if as_of.tzinfo is None:
        as_of = as_of.tz_localize("UTC")
    if len(out) > 0:
        last_bar_close_time = out["timestamp"].iloc[-1] + EXPECTED_BAR_INTERVAL
        if last_bar_close_time > as_of:
            out = out.iloc[:-1].reset_index(drop=True)

    report = CleaningReport(
        n_input_rows=n_input,
        n_output_rows=len(out),
        n_duplicate_timestamps_dropped=n_duplicates_dropped,
        n_price_anomalies_dropped=n_price_anomalies_dropped,
        n_gaps_detected=len(gap_details),
        gap_details=gap_details,
        timezone="UTC",
    )
    return out, report
