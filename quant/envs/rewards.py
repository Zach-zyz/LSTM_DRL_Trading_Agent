from typing import Callable, Dict, Any
import numpy as np

# --- Registry ---
REWARD_REGISTRY = {}

def register_reward(name: str):
    """Decorator to register a reward function."""
    def decorator(func: Callable):
        REWARD_REGISTRY[name] = func
        return func
    return decorator

def get_reward_function(name: str) -> Callable:
    """Retrieve a registered reward function by name."""
    if name not in REWARD_REGISTRY:
        raise ValueError(f"Reward type '{name}' not found. Available: {list(REWARD_REGISTRY.keys())}")
    return REWARD_REGISTRY[name]

# --- Reward Implementations ---

@register_reward("simple_change")
def reward_simple_change(current_val: float, prev_val: float, **kwargs) -> float:
    """
    Base FinRL behavior: change in account value.
    """
    return current_val - prev_val

@register_reward("log_return")
def reward_log_return(current_val: float, prev_val: float, **kwargs) -> float:
    """
    Log return (or percentage change approximation): solves scaling issues.
    """
    if prev_val == 0:
        return 0.0
    return (current_val - prev_val) / prev_val

@register_reward("downside_penalty")
def reward_downside_penalty(current_val: float, prev_val: float, **kwargs) -> float:
    """
    Penalizes negative returns more heavily.
    Params:
        penalty: Multiplier for negative returns (default: 2.0).
    """
    penalty = kwargs.get("penalty", 2.0)
    
    if prev_val == 0:
        return 0.0
        
    pct_change = (current_val - prev_val) / prev_val
    
    if pct_change < 0:
        return pct_change * penalty
    return pct_change

@register_reward("risk_adjusted")
def reward_risk_adjusted(current_val: float, prev_val: float, **kwargs) -> float:
    """
    Subtracts a drawdown penalty from the return.
    Params:
        max_net_worth: Historical maximum net worth (passed by Env).
        dd_weight: Weight for drawdown penalty (default: 0.1).
    """
    max_val = kwargs.get("max_net_worth", current_val)
    dd_weight = kwargs.get("dd_weight", 0.1)
    
    if prev_val == 0:
        pct_change = 0.0
    else:
        pct_change = (current_val - prev_val) / prev_val
        
    drawdown = 0.0
    if max_val > 0:
        drawdown = (max_val - current_val) / max_val
        
    return pct_change - (dd_weight * drawdown)

@register_reward("day_trader")
def reward_day_trader(current_val: float, prev_val: float, **kwargs) -> float:
    """
    Day-trading 风格：
    - 只奖励 realized PnL（不看浮盈浮亏）
    - 用 exposure 惩罚隔夜重仓
    - 可选：用 turnover 轻微惩罚“完全不动”
    """
    if prev_val == 0:
        return 0.0

    realized_pnl = kwargs.get("realized_pnl", 0.0)  # 本 step 实现盈亏（env 里算好的）
    turnover = kwargs.get("turnover", 0.0)          # 本 step 换手率 [0, +inf)
    exposure = kwargs.get("exposure", 0.0)          # 当前股票市值 / 总资产 [0,1]

    # 1. 主体：只看 realized 收益率（scale-invariant）
    base = realized_pnl / prev_val

    # 2. 隔夜重仓惩罚：按“仓位比例”扣，不用美元，保持和 base 同量纲（百分比）
    #    这个系数可以之后慢慢调，比如 0.01 就是最多 -1% 左右
    overnight_penalty = -0.01 * exposure

    # 3. “躺平”惩罚（可选）：如果你想鼓励至少有一点点动作
    inactivity_penalty = 0.0
    min_turnover = 0.01  # 小于 1% 的换手就算“几乎没动”
    if turnover < min_turnover:
        inactivity_penalty = -0.001  # 固定 -0.1%，很轻的 nudging

    reward = base + overnight_penalty + inactivity_penalty
    return reward

