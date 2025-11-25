from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from finrl.meta.env_stock_trading.env_stocktrading import StockTradingEnv
from quant.baselines.registry import BASELINE_REGISTRY
from quant.envs.finrl_env import create_env

def evaluate_finrl(model, test_df: pd.DataFrame, env_kwargs: Dict) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    Evaluate a trained model on test_df using a raw FinRL StockTradingEnv, compatible with Gym/Gymnasium.
    Returns (df_perf, metrics).
    """
    e_test = create_env(df=test_df, env_kwargs=env_kwargs)

    reset_out = e_test.reset()
    obs = reset_out[0] if isinstance(reset_out, tuple) else reset_out

    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        step_out = e_test.step(action)
        if isinstance(step_out, tuple) and len(step_out) == 5:
            obs, reward, terminated, truncated, info = step_out
            done = bool(terminated or truncated)
        else:
            obs, reward, done, info = step_out

    account_value = pd.Series(getattr(e_test, "asset_memory", []), name="account_value")
    dates = pd.Series(getattr(e_test, "date_memory", list(range(len(account_value)))), name="date")
    df_perf = pd.concat([dates, account_value], axis=1)

    metrics: Dict[str, float] = {}
    if len(df_perf) >= 2:
        returns = df_perf["account_value"].pct_change().fillna(0.0)
        ann_factor = 252.0
        sharpe = float((returns.mean() / (returns.std() if returns.std() > 0 else np.nan)) * math.sqrt(ann_factor)) if returns.std() > 0 else 0.0
        total_return = float(df_perf["account_value"].iloc[-1] / df_perf["account_value"].iloc[0] - 1.0)
        cummax = df_perf["account_value"].cummax()
        max_drawdown = float((df_perf["account_value"] / cummax - 1.0).min())
        metrics = {
            "final_account_value": float(df_perf["account_value"].iloc[-1]),
            "total_return": total_return,
            "sharpe": sharpe,
            "max_drawdown": max_drawdown,
            "num_steps": int(len(df_perf) - 1),
        }
    else:
        metrics = {
            "final_account_value": float(df_perf["account_value"].iloc[-1]) if len(df_perf) > 0 else 0.0,
            "total_return": 0.0,
            "sharpe": 0.0,
            "max_drawdown": 0.0,
            "num_steps": 0,
        }

    return df_perf, metrics



def run_baseline(
    test_df: pd.DataFrame, 
    env_kwargs: Dict, 
    initial_amount: float, 
    strategy: str = "buy_and_hold",
) -> pd.DataFrame:
    """
    Run a baseline strategy on the test set.
    """
    if strategy not in BASELINE_REGISTRY:
        raise ValueError(f"Unknown baseline strategy: {strategy}")

    baseline_fn = BASELINE_REGISTRY[strategy]
    
    return baseline_fn(
        test_df=test_df,
        initial_amount=initial_amount,
        env_kwargs=env_kwargs,
    )
    
    
