from __future__ import annotations

from typing import Dict

import pandas as pd
from stable_baselines3 import PPO
from quant.envs.finrl_env import create_env


def train_ppo_finrl(
    train_df: pd.DataFrame,
    env_kwargs: Dict,
    total_timesteps: int = 200_000,
    policy: str = "MlpPolicy",
    ent_coef: float = 0.0,
    learning_rate: float = 0.0003,
):
    """
    Train PPO using FinRL's StockTradingEnv. Pass the raw env (no explicit DummyVecEnv).
    """
    e_train = create_env(df=train_df, env_kwargs=env_kwargs)
    
    model = PPO(
        policy=policy, 
        env=e_train, 
        verbose=1,
        ent_coef=ent_coef,
        learning_rate=learning_rate
    )
    
    model.learn(total_timesteps=total_timesteps)
    return model
