# Minimal FinRL training & evaluation pipeline
from quant.config import Config, get_config
from quant.data.fetch import download_from_config
from quant.data.preprocess import feature_engineer, split_train_test
from quant.envs.finrl_env import build_env_kwargs
from quant.training.ppo_train import train_ppo_finrl
from quant.evaluation.finrl_eval import evaluate_finrl

import pandas as pd
import matplotlib.pyplot as plt
import logging

logger = logging.getLogger(__name__)

def main():
    cfg = get_config("configs/TSLA.yaml")

    data_raw = download_from_config(cfg.finrl)
    data_fe = feature_engineer(data_raw, indicators=list(cfg.finrl.indicators))

    end_date = cfg.finrl.end_date or data_raw["date"].max()
    train_df, test_df = split_train_test(
        data_fe, cfg.finrl.start_date, cfg.finrl.split_date, end_date
    )
    
    logger.info(f"Train data shape: {train_df.shape}")
    logger.info(f"Test data shape: {test_df.shape}")
    
    env_kwargs = build_env_kwargs(
        train_df=train_df,
        indicators=list(cfg.finrl.indicators),
        initial_amount=cfg.finrl.initial_capital,
        transaction_cost_pct=cfg.finrl.transaction_cost_pct,
        reward_scaling=cfg.finrl.reward_scaling,
        reward_type=cfg.env.reward_type,
        reward_params=cfg.env.reward_params,
    ).as_dict()
    
    model = train_ppo_finrl(
        train_df=train_df,
        env_kwargs=env_kwargs,
        total_timesteps=cfg.train.total_timesteps,
        policy=cfg.train.policy,
    )
    
    logger.info(f"Model trained successfully")
    
    df_perf, metrics = evaluate_finrl(model, test_df=test_df, env_kwargs=env_kwargs)
    logger.info(f"Evaluation metrics: {metrics}")
    
    logger.info(f"Training finished.")
    model.save(f"models/ppo_finrl_{cfg.finrl.tickers[0]}")
    logger.info(f"checkpoint saved to {f'models/ppo_finrl_{cfg.finrl.tickers[0]}'}")
    
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(pd.to_datetime(df_perf["date"]), df_perf["account_value"], label="Account Value")
    ax.set_title("Test Account Value")
    ax.set_xlabel("Date")
    ax.set_ylabel("Value")
    ax.legend()
    plt.savefig(f"plots/ppo_finrl_{cfg.finrl.tickers[0]}.png")
    logger.info(f"plot saved to {f'plots/ppo_finrl_{cfg.finrl.tickers[0]}.png'}")
    plt.close()
    
    logger.info(f"Training finished.")
    
if __name__ == "__main__":
    main()