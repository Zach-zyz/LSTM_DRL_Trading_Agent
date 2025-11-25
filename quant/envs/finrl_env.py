from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Any
import numpy as np

import pandas as pd
from finrl.meta.env_stock_trading.env_stocktrading import StockTradingEnv
from quant.envs.rewards import get_reward_function

import logging
logger = logging.getLogger(__name__)

@dataclass
class FinRLEnvKwargs:
    hmax: int
    initial_amount: float
    buy_cost_pct: List[float]
    sell_cost_pct: List[float]
    state_space: int
    stock_dim: int
    tech_indicator_list: List[str]
    action_space: int
    reward_scaling: float
    num_stock_shares: List[int]
    reward_type: str
    reward_params: Dict[str, Any]

    def as_dict(self) -> Dict:
        return {
            "hmax": self.hmax,
            "initial_amount": self.initial_amount,
            "buy_cost_pct": self.buy_cost_pct,
            "sell_cost_pct": self.sell_cost_pct,
            "state_space": self.state_space,
            "stock_dim": self.stock_dim,
            "tech_indicator_list": self.tech_indicator_list,
            "action_space": self.action_space,
            "reward_scaling": self.reward_scaling,
            "num_stock_shares": self.num_stock_shares,
            "reward_type": self.reward_type,
            "reward_params": self.reward_params,
        }


class DynamicRewardEnv(StockTradingEnv):
    def __init__(self, df: pd.DataFrame, reward_type: str, reward_params: Dict, **kwargs):
        super().__init__(df=df, **kwargs)
        self.reward_func = get_reward_function(reward_type)
        self.reward_params = reward_params
        self.max_net_worth = self.initial_amount
        self.position_shares = np.zeros(self.stock_dim, dtype=np.float64)
        self.position_cost = np.zeros(self.stock_dim, dtype=np.float64)
        self.realized_pnl_memory: List[float] = [0.0]

    def step(self, actions):
        # Capture state before step to calculate turnover if needed
        # But actions are the *intended* trades.
        # In FinRL, `actions` are usually `actions * hmax`.
        # Let's just take the raw actions passed in.
        prev_shares = np.array(self.state[1 : 1 + self.stock_dim], dtype=np.float64)
        prev_prices = np.array(
            self.state[1 + self.stock_dim : 1 + 2 * self.stock_dim],
            dtype=np.float64,
        )
         # === 1. 调用 FinRL 原始 step，让它正常更新现金/持仓/asset_memory 等 ===
        step_result = super().step(actions)
        
        # Handle 4-tuple (gym) or 5-tuple (gymnasium) return
        if len(step_result) == 5:
            obs, _, terminated, truncated, info = step_result
        else:
            obs, _, terminated, info = step_result
            truncated = False


        # === 2. 组合净值，顺便维护 max_net_worth（可供 reward 使用） ===
        current_val = self.asset_memory[-1]
        prev_val = self.asset_memory[-2] if len(self.asset_memory) > 1 else self.initial_amount
        self.max_net_worth = max(self.max_net_worth, current_val)

        # === 3. 读取 step 之后的持仓 & 价格（新的 state） ===
        new_shares = np.array(self.state[1 : 1 + self.stock_dim], dtype=np.float64)
        new_prices = np.array(
            self.state[1 + self.stock_dim : 1 + 2 * self.stock_dim],
            dtype=np.float64,
        )
        
        # 本 step 真正执行后的持仓变化（考虑了现金/持仓限制）
        delta_shares = new_shares - prev_shares
        
        
        # === 4. 逐标的计算本 step 的 realized PnL & turnover，并更新 position_cost / position_shares ===
        realized_pnl_step = 0.0
        dollar_turnover = 0.0
        share_turnover = float(np.sum(np.abs(delta_shares)))
        
        
        for i in range(self.stock_dim):
            qty = delta_shares[i]
            price = prev_prices[i]
            
            if np.isclose(qty, 0.0):
                continue
            
            if qty > 0:
                logger.info(f"Buying {qty} shares of stock_{i} at {price}, day={self.day}")
                old_pos = self.position_shares[i]
                old_cost = self.position_cost[i]
                new_pos = old_pos + qty
                
                self.position_cost[i] = old_cost + qty * price
                self.position_shares[i] = new_pos
                
                dollar_turnover += qty * price
            else:
                logger.info(f"Selling {qty} shares of stock_{i} at {price}, day={self.day}")
                sell_qty = -qty
                held = self.position_shares[i]
                if held <= 0:
                    continue
                
                real_sell = min(sell_qty, held) 
                avg_cost = self.position_cost[i] / held if held > 0 else 0.0
                
                realized_pnl_step += (price - avg_cost) * real_sell
                dollar_turnover += real_sell * price
                
                self.position_shares[i] = held - real_sell
                self.position_cost[i] -= avg_cost * real_sell
                
                if self.position_shares[i] <= 0:
                    self.position_cost[i] = 0.0
                    self.position_shares[i] = 0.0
                    
        stock_value_prev = float(np.sum(prev_shares * prev_prices))
        turnover = 0.0
        if stock_value_prev > 0:
            turnover = dollar_turnover / stock_value_prev
                
        self.realized_pnl_memory.append(self.realized_pnl_memory[-1] + realized_pnl_step)

        # === 5. 当前步末的股票市值 & 曝险比例（exposure） ===
        stock_value = float(np.sum(new_shares * new_prices))
        exposure = stock_value / current_val if current_val > 0 else 0.0

        # === 6. 拼装传给 reward_func 的 kwargs ===
        calc_kwargs = self.reward_params.copy()
        calc_kwargs.update({
            "max_net_worth": self.max_net_worth,
            "step_idx": len(self.asset_memory),
            "share_turnover": share_turnover,
            "dollar_turnover": dollar_turnover,
            "turnover": turnover,
            "realized_pnl": realized_pnl_step,
            "exposure": exposure,
        })

        custom_reward = self.reward_func(current_val, prev_val, **calc_kwargs)
        scaled_reward = custom_reward * self.reward_scaling

        if len(step_result) == 5:
            return obs, scaled_reward, terminated, truncated, info
        else:
            return obs, scaled_reward, terminated, info
        
    def reset(self, **kwargs):
        obs = super().reset(**kwargs)

        self.max_net_worth = self.initial_amount
        self.position_shares[:] = 0.0
        self.position_cost[:] = 0.0
        self.realized_pnl_memory = [0.0]

        return obs


def build_env_kwargs(
    train_df: pd.DataFrame,
    indicators: List[str],
    initial_amount: float,
    transaction_cost_pct: float,
    reward_scaling: float,
    reward_type: str = "simple_change",
    reward_params: Dict[str, Any] = None,
) -> FinRLEnvKwargs:
    if reward_params is None:
        reward_params = {}
        
    stock_dim = int(train_df.tic.nunique())
    if stock_dim <= 0:
        raise ValueError("train_df must contain at least one ticker in column `tic`")
    state_space = 1 + 2 * stock_dim + len(indicators) * stock_dim
    num_stock_shares = [0] * stock_dim
    buy_cost_pct = [transaction_cost_pct] * stock_dim
    sell_cost_pct = [transaction_cost_pct] * stock_dim

    return FinRLEnvKwargs(
        hmax=100,
        initial_amount=initial_amount,
        buy_cost_pct=buy_cost_pct,
        sell_cost_pct=sell_cost_pct,
        state_space=state_space,
        stock_dim=stock_dim,
        tech_indicator_list=indicators,
        action_space=stock_dim,
        reward_scaling=reward_scaling,
        num_stock_shares=num_stock_shares,
        reward_type=reward_type,
        reward_params=reward_params,
    )


def create_env(df: pd.DataFrame, env_kwargs: Dict) -> StockTradingEnv:
    # Separate reward args from the rest to avoid passing them twice if super doesn't want them
    # But DynamicRewardEnv takes them explicitly.
    return DynamicRewardEnv(df=df, **env_kwargs)
