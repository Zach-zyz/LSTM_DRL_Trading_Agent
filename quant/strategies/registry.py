"""
Registry and interfaces for rule-based trading strategies.

The idea:
- A *strategy* is a pure function that takes in a feature-enriched price
  DataFrame and some parameters, and returns a positions DataFrame.
- This keeps things compatible with your existing data pipeline.

Interface (recommended):

    def run_strategy(data: pd.DataFrame, params: Dict[str, Any]) -> pd.DataFrame:
        \"\"\"Return positions over time.

        Expected return format (long-form):
            columns: [\"date\", \"tic\", \"position\"]
            - position: desired exposure per asset (e.g., -1, 0, 1 or weight in [-1, 1])

        You are free to extend this schema, but the backtest engine will
        at minimum expect these three columns.
        \"\"\"
        ...

You will implement concrete strategies in separate modules and register them
via STRATEGY_REGISTRY below.
"""

from typing import Callable, Dict

import pandas as pd

StrategyFn = Callable[[pd.DataFrame, Dict], pd.DataFrame]

STRATEGY_REGISTRY: Dict[str, StrategyFn] = {}


def register_strategy(name: str) -> Callable[[StrategyFn], StrategyFn]:
    \"\"\"Decorator to register a strategy by name.

    Example:
        @register_strategy(\"ema_crossover\")
        def run_ema_crossover(data, params):
            ...
    \"\"\"

    def decorator(fn: StrategyFn) -> StrategyFn:
        STRATEGY_REGISTRY[name] = fn
        return fn

    return decorator

