#!/usr/bin/env python
import argparse
import os
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from stable_baselines3 import PPO

from quant.config import get_config
from quant.data.fetch import download_from_config
from quant.data.preprocess import feature_engineer, split_train_test
from quant.envs.finrl_env import build_env_kwargs, create_env
from quant.evaluation.finrl_eval import evaluate_finrl, run_baseline

def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained PPO model against Buy & Hold baseline.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config used for training")
    parser.add_argument("--model_path", type=str, required=True, help="Path to the .zip model file")
    parser.add_argument("--output_dir", type=str, default="plots", help="Directory to save evaluation plots")
    args = parser.parse_args()

    # 1. Load Config
    print(f"Loading config from {args.config}...")
    cfg = get_config(args.config)

    # 2. Fetch & Prepare Data
    print("Fetching data...")
    data_raw = download_from_config(cfg.finrl)
    data_fe = feature_engineer(data_raw, indicators=list(cfg.finrl.indicators))
    
    end_resolved = cfg.finrl.end_date or data_raw["date"].max()
    _, test_df = split_train_test(
        data_fe, cfg.finrl.start_date, cfg.finrl.split_date, end_resolved
    )
    
    print(f"Test data range: {test_df['date'].min()} to {test_df['date'].max()}")

    # 3. Build Environment Args
    env_kwargs = build_env_kwargs(
        train_df=test_df,
        indicators=list(cfg.finrl.indicators),
        initial_amount=cfg.finrl.initial_capital,
        transaction_cost_pct=cfg.finrl.transaction_cost_pct,
        reward_scaling=cfg.finrl.reward_scaling,
        reward_type=cfg.env.reward_type,
        reward_params=cfg.env.reward_params,
    ).as_dict()

    # 4. Load Model
    print(f"Loading model from {args.model_path}...")
    if not os.path.exists(args.model_path):
        raise FileNotFoundError(f"Model file not found: {args.model_path}")
    
    model = PPO.load(args.model_path)

    # 5. Run Evaluation (Manual Rollout)
    print("Running RL evaluation & capturing details...")
    e_eval = create_env(test_df, env_kwargs)
    obs, _ = e_eval.reset()
    
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = e_eval.step(action)
        done = terminated or truncated
        
    # --- Extract Detailed Memory ---
    # e_eval.asset_memory: Total account value [initial, step1, step2...]
    # e_eval.date_memory: Dates [initial, step1, step2...]
    # e_eval.actions_memory: List of action arrays [step1, step2...]
    # e_eval.state_memory: List of state arrays
    # e_eval.reward_memory: List of rewards
    
    # Unfortunately, FinRL StockTradingEnv doesn't always store 'portfolio_memory' (cash vs stock value) clearly
    # in a simple list. But it might have `e_eval.save_asset_memory()` which creates a dataframe.
    # Or we can access `e_eval.portfolio_return_memory`.
    # Let's look for `e_eval.asset_memory` and `e_eval.stocks_memory` (shares held).
    
    account_memory = e_eval.asset_memory
    date_memory = e_eval.date_memory
    actions_memory = e_eval.actions_memory 
    
    # Try to access stocks memory (shares held)
    # Note: In some FinRL versions it is `stocks_memory` or `stock_memory`
    # It's usually a list of arrays, shape (steps, num_stocks)
    stocks_memory = getattr(e_eval, "stocks_memory", getattr(e_eval, "stock_memory", None))
    
    # Align lengths
    num_steps = len(actions_memory)
    plot_dates = date_memory[:num_steps]
    
    # 6. Run Baseline
    print("Running Buy & Hold baseline...")
    df_bh = run_baseline(
        test_df=test_df,
        env_kwargs=env_kwargs,
        initial_amount=cfg.finrl.initial_capital,
        strategy="buy_and_hold",
    )
    
    # Metrics
    final_val = account_memory[-1]
    total_return = (final_val / cfg.finrl.initial_capital) - 1.0
    bh_final = df_bh["account_value"].iloc[-1]
    bh_return = (bh_final / cfg.finrl.initial_capital) - 1.0
    
    print(f"\n[PPO] Final: {final_val:.2f}, Return: {total_return:.2%}")
    print(f"[B&H] Final: {bh_final:.2f}, Return: {bh_return:.2%}")

    # 7. Plotting (The 4-Panel Dashboard)
    os.makedirs(args.output_dir, exist_ok=True)
    
    fig, axes = plt.subplots(4, 1, figsize=(14, 16), sharex=True, gridspec_kw={'height_ratios': [2, 1, 1, 1]})
    ax1, ax2, ax3, ax4 = axes
    
    tickers = cfg.finrl.tickers
    
    # --- Panel 1: Account Value ---
    ax1.plot(pd.to_datetime(date_memory[:len(account_memory)]), account_memory, label="PPO Agent", linewidth=2)
    ax1.plot(pd.to_datetime(df_bh["date"]), df_bh["account_value"], label="Buy & Hold", linestyle="--", alpha=0.7, color='orange')
    ax1.set_title(f"Performance Dashboard: {', '.join(tickers)}")
    ax1.set_ylabel("Account Value ($)")
    ax1.legend(loc="upper left")
    ax1.grid(True, alpha=0.3)
    
    # --- Panel 2: Actions (Shares Traded) ---
    actions_array = np.array(actions_memory) # (steps, tickers)
    for i, ticker in enumerate(tickers):
        if i < actions_array.shape[1]:
            ax2.bar(pd.to_datetime(plot_dates), actions_array[:, i], label=ticker, alpha=0.6, width=1.0)
    ax2.set_ylabel("Daily Trades (Shares)")
    ax2.legend(loc="upper right", fontsize="small", ncol=len(tickers))
    ax2.grid(True, alpha=0.3)
    ax2.axhline(0, color='black', linewidth=0.5)
    
    # --- Panel 3: Position Holdings (Shares Held) ---
    if stocks_memory is not None:
        stocks_array = np.array(stocks_memory) # (steps, tickers) NOTE: Sometimes len is steps+1
        # Slice to match dates
        stocks_array = stocks_array[:len(plot_dates)] 
        
        # Plot as lines
        for i, ticker in enumerate(tickers):
            if i < stocks_array.shape[1]:
                ax3.plot(pd.to_datetime(plot_dates), stocks_array[:, i], label=ticker, linewidth=1.5)
        ax3.set_ylabel("Positions (Shares Held)")
        ax3.legend(loc="upper right", fontsize="small", ncol=len(tickers))
        ax3.grid(True, alpha=0.3)
    else:
        ax3.text(0.5, 0.5, "Position data not available in Env memory", ha='center', va='center')
        
    # --- Panel 4: Cash vs Invested (Approximate) ---
    # We can try to reconstruct cash if not explicitly stored
    # Cash = Account Value - sum(Shares * Price)
    # But getting exact Price history aligned here is tricky without re-querying DF.
    # Easier approach: Just plot Total Account Value again or Turbulence if available.
    # Let's plot "Portfolio Weights" if possible, or just leave as Cash check.
    # Actually, FinRL Env usually has `asset_memory` = Cash + StockVal.
    # Let's skip exact Cash split calculation for now unless we do a heavy merge.
    # Instead, let's plot "Action Magnitude" (Activity Level)
    
    activity = np.sum(np.abs(actions_array), axis=1)
    ax4.plot(pd.to_datetime(plot_dates), activity, color='purple', label="Total Market Activity")
    ax4.set_ylabel("Total Shares Traded")
    ax4.set_xlabel("Date")
    ax4.legend(loc="upper right")
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    plot_filename = f"dashboard_{os.path.basename(args.config).replace('.yaml', '')}.png"
    save_path = os.path.join(args.output_dir, plot_filename)
    plt.savefig(save_path)
    print(f"\nDashboard saved to: {save_path}")
    plt.close()

if __name__ == "__main__":
    main()
