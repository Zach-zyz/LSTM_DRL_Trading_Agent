#!/usr/bin/env python
import argparse
import pandas as pd
import numpy as np
from pprint import pprint

from quant.config import get_config
from quant.data.fetch import download_from_config
from quant.data.preprocess import feature_engineer, split_train_test
from quant.envs.finrl_env import build_env_kwargs, create_env

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/real_portfolio.yaml", help="Path to YAML config")
    args = parser.parse_args()

    print(f"Loading config from {args.config}...")
    cfg = get_config(args.config)

    # 1. Download & Process Data (Exactly like train.py)
    print("Fetching data...")
    data_raw = download_from_config(cfg.finrl)
    data_fe = feature_engineer(data_raw, indicators=list(cfg.finrl.indicators))
    
    # 2. Split Data (Use the Training Split to be consistent)
    end_resolved = cfg.finrl.end_date or data_raw["date"].max()
    train_df, _ = split_train_test(
        data_fe, cfg.finrl.start_date, cfg.finrl.split_date, end_resolved
    )
    
    print(f"Data Shape: {train_df.shape}")
    print(f"Unique Tickers: {train_df['tic'].nunique()}")
    print(f"Unique Dates: {train_df['date'].nunique()}")

    # 3. Build Environment
    print("Building environment...")
    env_kwargs = build_env_kwargs(
        train_df=train_df,
        indicators=list(cfg.finrl.indicators),
        initial_amount=cfg.finrl.initial_capital,
        transaction_cost_pct=cfg.finrl.transaction_cost_pct,
        reward_scaling=cfg.finrl.reward_scaling,
        reward_type=cfg.env.reward_type,
        reward_params=cfg.env.reward_params,
    ).as_dict()

    env = create_env(train_df, env_kwargs)

    # 4. Reset and Check
    print("Resetting environment...")
    reset_out = env.reset()
    # Gym vs Gymnasium compatibility
    if isinstance(reset_out, tuple):
        obs = reset_out[0]
    else:
        obs = reset_out

    # Ensure we can inspect as numpy array
    import numpy as np
    obs_arr = np.array(obs)

    print(f"\n[Observation]")
    print(f"Type: {type(obs)}")
    print(f"Shape: {obs_arr.shape}")
    print(f"Sample (first 10 elements): {obs_arr[:10]}")
    
    print("\n[Action Space]")
    print(env.action_space)

    print("\n[Taking a Random Step...]")
    action = env.action_space.sample()
    step_out = env.step(action)
    if isinstance(step_out, tuple) and len(step_out) == 5:
        obs2, reward, terminated, truncated, info = step_out
    else:
        obs2, reward, done, info = step_out
        terminated, truncated = done, False
    
    print(f"Reward: {reward}")
    print(f"Info: {info}")

    # 5. Inspect Internal Variables
    print("\n" + "="*40)
    print("ENVIRONMENT INTERNAL STATE")
    print("="*40)
    
    # Check for Memory Attributes
    memories = ["asset_memory", "rewards_memory", "actions_memory", "date_memory"]
    for mem in memories:
        if hasattr(env, mem):
            val = getattr(env, mem)
            print(f"[{mem}]: Length {len(val)}")
            if len(val) > 0:
                print(f"  Last Value: {val[-1]}")
    
    print("\n[Data Attribute Check]")
    # Check if 'volume' is accessible in the internal data
    if hasattr(env, "data"):
        print("env.data columns:", env.data.columns.tolist())
        if "volume" in env.data.columns:
            print("SUCCESS: 'volume' column is present in env.data!")
        else:
            print("WARNING: 'volume' column is MISSING from env.data")

if __name__ == "__main__":
    main()
