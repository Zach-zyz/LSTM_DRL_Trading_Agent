"""
Example strategy skeleton: EMA Crossover.

This file is intentionally left with TODOs for you to implement your own
entry/exit logic. The backtest engine will consume the positions this
strategy outputs.
"""

from typing import Dict

import pandas as pd

from .registry import register_strategy


@register_strategy("ema_crossover")
def run_ema_crossover(data: pd.DataFrame, params: Dict) -> pd.DataFrame:
    """
    EMA crossover strategy (SKELETON).

    Expected input:
        data: feature-engineered DataFrame with columns at least:
            - date
            - tic
            - close
            - any indicators you want to use (e.g., 'close_30_sma', 'close_60_sma')
        params: dict of hyper-parameters, e.g.:
            - fast_window
            - slow_window
            - min_hold_days

    Expected output:
        A long-form DataFrame with columns:
            - date
            - tic
            - position  (e.g., -1 for short, 0 for flat, +1 for long)

    NOTE: The concrete trading rules are left as TODOs for you to fill in.
    """
    df = data.copy().sort_values(["date", "tic"])

    # TODO: implement your EMA calculation or reuse existing columns.
    # Example (if you want to compute here instead of relying on features):
    #
    # fast_window = params.get("fast_window", 10)
    # slow_window = params.get("slow_window", 30)
    # df["ema_fast"] = (
    #     df.groupby("tic")["close"].transform(lambda x: x.ewm(span=fast_window).mean())
    # )
    # df["ema_slow"] = (
    #     df.groupby("tic")["close"].transform(lambda x: x.ewm(span=slow_window).mean())
    # )

    # TODO: define your signal/position logic:
    # Example idea:
    #   if ema_fast > ema_slow -> position = 1
    #   if ema_fast < ema_slow -> position = -1
    #   else -> 0
    #
    # For now, we return a placeholder: always flat (0 position).

    positions = df[["date", "tic"]].copy()
    positions["position"] = 0.0  # TODO: replace with real signal logic

    return positions

