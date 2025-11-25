from dataclasses import dataclass, field
from typing import Dict, Any


@dataclass
class DataConfig:
    ticker: str = "SPY"
    # Legacy yfinance-only fields (kept for backward-compat scripts)
    period: str = "5y"
    interval: str = "1d"
    auto_adjust: bool = True  # yfinance: True => Close is already adjusted


@dataclass
class FeatureConfig:
    rsi_length: int = 14
    ema_fast: int = 10
    ema_slow: int = 20
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    volatility_window: int = 20


@dataclass
class EnvConfig:
    window_size: int = 30
    trading_cost: float = 0.001
    dd_penalty: float = 0.0
    reward_type: str = "log_return"
    reward_params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TrainConfig:
    total_timesteps: int = 100_000
    policy: str = "MlpPolicy"
    ent_coef: float = 0.0  # Entropy coefficient for PPO (default 0.0)
    learning_rate: float = 0.0003 # Default PPO learning rate


@dataclass
class StrategyConfig:
    """
    Configuration for rule-based strategies (non-RL).
    """
    strategy_name: str = ""  # e.g., "ema_crossover"
    strategy_params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class FinRLConfig:
    """
    Configuration aligned with the FinRL tutorial pipeline.
    """
    tickers: tuple[str, ...] = ("SPY",)
    start_date: str = "2019-10-01"
    end_date: str = ""  # empty -> use today at runtime
    split_date: str = "2022-01-01"
    time_interval: str = "1D"
    initial_capital: float = 100000.0
    transaction_cost_pct: float = 0.001
    reward_scaling: float = 1.0
    indicators: tuple[str, ...] = (
        "macd",
        "rsi",
        "cci",
        "dx",
        "close_30_sma",
        "close_60_sma",
    )


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    env: EnvConfig = field(default_factory=EnvConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    finrl: FinRLConfig = field(default_factory=FinRLConfig)
