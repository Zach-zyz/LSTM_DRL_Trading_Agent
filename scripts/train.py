#!/usr/bin/env python
from quant.config import get_config
from quant.data.fetch import download_from_config
from quant.data.preprocess import feature_engineer, split_train_test
from quant.envs.finrl_env import build_env_kwargs
from quant.training.ppo_train import train_ppo_finrl
from quant.evaluation.finrl_eval import evaluate_finrl


def main():
    # Optional external YAML config
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, help="Path to YAML config", default=None)
    args = parser.parse_args()
    cfg = get_config(args.config)
    end_date = cfg.finrl.end_date  # may be empty -> handled by download_from_config

    # 1) Download raw data
    data_raw = download_from_config(cfg.finrl)
    # 2) Feature engineering
    data_fe = feature_engineer(data_raw, indicators=list(cfg.finrl.indicators))
    # 3) Split
    end_resolved = end_date or data_raw["date"].max()
    train_df, test_df = split_train_test(
        data_fe, cfg.finrl.start_date, cfg.finrl.split_date, end_resolved
    )

    # 4) Build env kwargs and train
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
        ent_coef=cfg.train.ent_coef,
        learning_rate=cfg.train.learning_rate,
    ) 
    
    model_name = ""
    for ticker in cfg.finrl.tickers:
        model_name += ticker
    model_name += f"_{cfg.env.reward_type}"
    model_name += f"_{cfg.train.policy}"
    model_name += f"_{cfg.train.total_timesteps}"

    model.save(f"models/ppo_finrl_{model_name}.zip")
    print(f"Model saved to {f'models/ppo_finrl_{model_name}.zip'}")
    # 5) Evaluate on test set (raw env rollout)
    df_perf, metrics = evaluate_finrl(model, test_df=test_df, env_kwargs=env_kwargs)
    print("Training finished.")
    print("Evaluation metrics:")
    for k, v in metrics.items():
        print(f"- {k}: {v}")


if __name__ == "__main__":
    main()
