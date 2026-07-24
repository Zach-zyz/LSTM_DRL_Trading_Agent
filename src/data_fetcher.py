"""Fetch historical XAUUSD 5-min OHLC data from Twelve Data, respecting free-tier limits.

Free tier: max 5000 points/request, 8 requests/minute, 800 requests/day, no native
pagination. Longer history is backfilled by looping non-overlapping start/end date
windows and concatenating, throttled by inter_request_sleep_sec.
"""

from __future__ import annotations

import os
import time
from datetime import datetime, timedelta
from typing import Optional

import pandas as pd
from twelvedata import TDClient


class TwelveDataFetcher:
    def __init__(self, api_key: Optional[str] = None, cfg=None):
        self.cfg = cfg
        self.api_key = api_key or os.getenv("TWELVE_DATA_API_KEY")
        if not self.api_key:
            raise ValueError("Twelve Data API key not provided and TWELVE_DATA_API_KEY not set")
        self.client = TDClient(apikey=self.api_key)
        self.requests_made = 0

    def fetch_window(
        self,
        symbol: str,
        interval: str,
        start_date: str,
        end_date: str,
        outputsize: int = 5000,
    ) -> pd.DataFrame:
        """Single API call. Returns timestamp/open/high/low/close, UTC, ascending.
        Returns an empty DataFrame (not an error) if no data is available for the window.

        NOTE: outputsize must be passed explicitly even when start_date/end_date are
        given — empirically, Twelve Data silently defaults outputsize to 30 and
        returns only the most recent 30 bars ending at end_date if outputsize is
        omitted, ignoring most of the requested range."""
        ts = self.client.time_series(
            symbol=symbol,
            interval=interval,
            start_date=start_date,
            end_date=end_date,
            outputsize=outputsize,
            timezone="UTC",
        )
        self.requests_made += 1

        try:
            data = ts.as_pandas()
        except Exception:
            return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close"])

        if data is None or data.empty:
            return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close"])

        data = data.reset_index().rename(columns={"datetime": "timestamp"})
        data.columns = [c.lower() for c in data.columns]
        data = data[["timestamp", "open", "high", "low", "close"]].copy()
        data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True)
        for col in ["open", "high", "low", "close"]:
            data[col] = pd.to_numeric(data[col], errors="coerce")
        data = data.sort_values("timestamp").reset_index(drop=True)
        return data

    def fetch_history(
        self,
        symbol: str,
        interval: str,
        start_date: str,
        end_date: Optional[str] = None,
        request_max_points: int = 5000,
        requests_per_day: int = 800,
        inter_request_sleep_sec: float = 8.0,
        window_days: int = 14,
    ) -> pd.DataFrame:
        """Loop-fetch non-overlapping date windows walking backward from end_date
        to start_date, sized to stay under request_max_points (5-min bars,
        ~288/day at 24h coverage, so window_days=14 -> ~4032 bars, safely under 5000).
        Stops early (and reports the empirical history boundary) if a window comes
        back empty. Tracks request count against the daily quota."""
        end_dt = pd.Timestamp(end_date, tz="UTC") if end_date else pd.Timestamp.utcnow().floor("min")
        start_dt = pd.Timestamp(start_date, tz="UTC")

        chunks: list[pd.DataFrame] = []
        cursor_end = end_dt
        empirical_start: Optional[pd.Timestamp] = None

        while cursor_end > start_dt:
            if self.requests_made >= requests_per_day:
                print(f"Reached daily request quota ({requests_per_day}); stopping backfill early.")
                break

            cursor_start = max(cursor_end - timedelta(days=window_days), start_dt)

            window_df = self.fetch_window(
                symbol=symbol,
                interval=interval,
                start_date=cursor_start.strftime("%Y-%m-%d %H:%M:%S"),
                end_date=cursor_end.strftime("%Y-%m-%d %H:%M:%S"),
                outputsize=request_max_points,
            )

            if window_df.empty:
                empirical_start = cursor_end
                print(f"No data returned for window ending {cursor_end}; "
                      f"treating this as the empirical history boundary and stopping.")
                break

            chunks.append(window_df)
            cursor_end = cursor_start
            time.sleep(inter_request_sleep_sec)

        if not chunks:
            return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close"])

        result = pd.concat(chunks, ignore_index=True)
        result = result.drop_duplicates(subset="timestamp").sort_values("timestamp").reset_index(drop=True)

        if empirical_start is not None:
            print(f"Empirical data availability: from {result['timestamp'].min()} onward "
                  f"(requested start was {start_dt}).")

        print(f"Fetched {len(result)} bars using {self.requests_made} API requests.")
        return result

    def save_raw(self, df: pd.DataFrame, path: str) -> str:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        df.to_csv(path, index=False)
        print(f"Saved {len(df)} rows to {path}")
        return path
