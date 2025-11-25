#!/usr/bin/env python
"""
Run a rule-based strategy on the same data pipeline as PPO and produce
an equity curve + basic metrics.

This is intentionally thin:
- Data loading & feature engineering reuse the existing train/eval pipeline.
- Strategy selection is driven by config.strategy.strategy_name.
- Actual strategy logic lives in quant/strategies/*.py and is left for you
  to implement (see TODOs).
"""

import argparse
import os
from typing import Dict

import matplotlib.pyplot as plt
import pandas as pd

from quant.config import get_config
from quant.data.fetch import download_from_config
from quant.data.preprocess import feature_engineer, split_train_test
from quant.backtest import run_backtest
from quant.strategies import STRATEGY_REGISTRY


def _load_strategy(name: str):
    if name not in STRATEGY_REGISTRY:
        available = list(STRATEGY_REGISTRY.keys())
        raise ValueError(
            f"Unknown strategy '{name}'. Available strategies: {available}"
        )
    return STRATEGY_REGISTRY[name]


def main():
    parser = argparse.ArgumentParser(description="Run rule-based strategy backtest.")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML config (same style as PPO configs).",
    )
    parser.add_argument(
        "--strategy",
        type=str,
        default=None,
        help="Override strategy_name from config.strategy.strategy_name.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="plots",
        help="Directory to save plots.",
    )
    args = parser.parse_args()

    cfg = get_config(args.config)

    # Determine strategy name & params
    strategy_name: str = args.strategy or getattr(cfg.strategy, "strategy_name", "")
    strategy_params: Dict = getattr(cfg.strategy, "strategy_params", {}) or {}

    if not strategy_name:
        raise ValueError(
            "No strategy_name provided. "
            "Set cfg.strategy.strategy_name in YAML or pass --strategy."
        )

    strategy_fn = _load_strategy(strategy_name)

    # 1) Download & preprocess data (same as train.py)
    print(f"Loading config from {args.config}...")
    print("Downloading data...")
    data_raw = download_from_config(cfg.finrl)
    data_fe = feature_engineer(data_raw, indicators=list(cfg.finrl.indicators))

    end_resolved = cfg.finrl.end_date or data_raw["date"].max()
    train_df, test_df = split_train_test(
        data_fe, cfg.finrl.start_date, cfg.finrl.split_date, end_resolved
    )

    # You can choose whether to run on test set only or full data
    # Here we use test_df by default.
    data_for_strategy = test_df.copy()

    print(
        f"Running strategy '{strategy_name}' on "
        f"{len(data_for_strategy['date'].unique())} days, "
        f"{data_for_strategy['tic'].nunique()} tickers."
    )

    # 2) Run strategy to generate positions
    positions_df = strategy_fn(data_for_strategy, strategy_params)

    # Basic validation
    required_cols = {"date", "tic", "position"}
    if not required_cols.issubset(positions_df.columns):
        raise ValueError(
            f"Strategy '{strategy_name}' must return columns {required_cols}, "
            f"got {list(positions_df.columns)}"
        )

    # 3) Backtest
    prices_df = data_for_strategy[["date", "tic", "close"]].copy()
    df_perf, metrics = run_backtest(
        prices_df=prices_df,
        positions_df=positions_df,
        initial_capital=cfg.finrl.initial_capital,
        transaction_cost_pct=cfg.finrl.transaction_cost_pct,
    )

    print("\n=== Strategy Backtest Metrics ===")
    for k, v in metrics.items():
        print(f"- {k}: {v}")

    # 4) Plot equity curve
    os.makedirs(args.output_dir, exist_ok=True)
    tickers_label = ",".join(cfg.finrl.tickers)
    base_name = os.path.splitext(os.path.basename(args.config))[0]
    plot_path = os.path.join(
        args.output_dir, f"strategy_{strategy_name}_{base_name}.png"
    )

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(pd.to_datetime(df_perf["date"]), df_perf["account_value"], label=strategy_name)
    ax.set_title(f"Strategy: {strategy_name} | Universe: {tickers_label}")
    ax.set_xlabel("Date")
    ax.set_ylabel("Account Value")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(plot_path)
    plt.close()

    print(f"\nEquity curve saved to: {plot_path}")


if __name__ == "__main__":
    main()

