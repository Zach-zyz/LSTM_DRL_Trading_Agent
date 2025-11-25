"""
Backtest module for rule-based strategies.

Provides a generic backtest engine that takes price data and target positions
and returns an equity curve plus summary metrics.
"""

from .engine import run_backtest  # noqa: F401

__all__ = ["run_backtest"]

