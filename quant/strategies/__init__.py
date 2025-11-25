"""
Strategy package for rule-based trading strategies.

You will add your own strategies under this package and register them
via `quant.strategies.registry.STRATEGY_REGISTRY`.
"""

from .registry import STRATEGY_REGISTRY  # re-export for convenience

__all__ = ["STRATEGY_REGISTRY"]

