from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd


@dataclass
class BacktestResult:
    equity_curve: pd.DataFrame
    metrics: Dict[str, float]


def _compute_metrics(df_perf: pd.DataFrame) -> Dict[str, float]:
    """Compute basic performance metrics from an equity curve."""
    if df_perf.empty:
        return {
            "final_account_value": 0.0,
            "total_return": 0.0,
            "sharpe": 0.0,
            "max_drawdown": 0.0,
            "num_steps": 0,
        }

    av = df_perf["account_value"].astype(float)
    returns = av.pct_change().fillna(0.0)
    ann_factor = 252.0
    if returns.std() > 0:
        sharpe = float((returns.mean() / returns.std()) * np.sqrt(ann_factor))
    else:
        sharpe = 0.0

    total_return = float(av.iloc[-1] / av.iloc[0] - 1.0) if len(av) > 1 else 0.0
    cummax = av.cummax()
    max_drawdown = float((av / cummax - 1.0).min())

    return {
        "final_account_value": float(av.iloc[-1]),
        "total_return": total_return,
        "sharpe": sharpe,
        "max_drawdown": max_drawdown,
        "num_steps": int(len(av) - 1),
    }


def run_backtest(
    prices_df: pd.DataFrame,
    positions_df: pd.DataFrame,
    initial_capital: float,
    transaction_cost_pct: float = 0.0,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    Generic backtest engine for rule-based strategies.

    Assumptions (to keep things simple and transparent):
    - prices_df: long-form with columns at least ["date", "tic", "close"]
    - positions_df: long-form with columns ["date", "tic", "position"]
        * position is the desired NUMBER OF SHARES to hold at the end of the day.
          (You can choose to interpret this as a weight in your own strategy
           and convert it to shares before passing here.)
    - Daily rebalancing:
        * At each date, we trade from previous holdings to target holdings.
        * Trades are executed at the close price of that date.
        * Transaction cost is applied as: cost = |delta_shares| * price * pct.

    TODOs for you (if/when needed):
    - Extend to support leverage / shorting constraints.
    - Add slippage models.
    - Support weight-based positions directly.
    """
    if prices_df.empty or positions_df.empty:
        df_perf = pd.DataFrame(columns=["date", "account_value"])
        return df_perf, _compute_metrics(df_perf)

    # Ensure consistency and sort
    prices = prices_df[["date", "tic", "close"]].copy()
    positions = positions_df[["date", "tic", "position"]].copy()

    prices["date"] = pd.to_datetime(prices["date"])
    positions["date"] = pd.to_datetime(positions["date"])

    prices = prices.sort_values(["date", "tic"]).reset_index(drop=True)
    positions = positions.sort_values(["date", "tic"]).reset_index(drop=True)

    # Align the date universe (intersection)
    common_dates = np.intersect1d(prices["date"].unique(), positions["date"].unique())
    prices = prices[prices["date"].isin(common_dates)].copy()
    positions = positions[positions["date"].isin(common_dates)].copy()

    # Wide format for easier math: index=date, columns=tic
    price_pivot = prices.pivot(index="date", columns="tic", values="close")
    pos_pivot = positions.pivot(index="date", columns="tic", values="position").reindex(
        index=price_pivot.index, columns=price_pivot.columns
    )

    # Fill missing positions as 0 (flat)
    pos_pivot = pos_pivot.fillna(0.0)

    dates = price_pivot.index
    tickers = list(price_pivot.columns)

    # Initialize portfolio
    cash = float(initial_capital)
    holdings = np.zeros(len(tickers), dtype=float)

    account_values = []

    for dt in dates:
        prices_today = price_pivot.loc[dt].values.astype(float)
        target_pos = pos_pivot.loc[dt].values.astype(float)

        # Desired vs current holdings (in shares)
        delta_shares = target_pos - holdings

        # Transaction cost
        trade_values = np.abs(delta_shares) * prices_today
        transaction_cost = float(trade_values.sum() * transaction_cost_pct)

        # Cash after trades
        cash_change = -(delta_shares * prices_today).sum() - transaction_cost
        cash += cash_change

        # Update holdings
        holdings = target_pos

        # Portfolio value
        stock_value = float((holdings * prices_today).sum())
        total_value = cash + stock_value
        account_values.append((dt, total_value))

    df_perf = pd.DataFrame(account_values, columns=["date", "account_value"])
    metrics = _compute_metrics(df_perf)
    return df_perf, metrics

