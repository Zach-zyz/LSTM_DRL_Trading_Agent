from __future__ import annotations

"""
Utilities to compare multiple equity curves on the same plot.

This is intentionally lightweight so you can call it from notebooks or
future scripts (e.g. comparing PPO vs Buy & Hold vs rule-based strategies).
"""

from typing import Dict

import matplotlib.pyplot as plt
import pandas as pd


def plot_equity_curves(
    curves: Dict[str, pd.DataFrame],
    output_path: str | None = None,
    title: str | None = None,
) -> None:
    """
    Plot multiple equity curves on the same axes.

    Args:
        curves: mapping from label -> DataFrame with columns ["date", "account_value"]
        output_path: optional path to save the figure (PNG). If None, just show().
        title: optional plot title.
    """
    fig, ax = plt.subplots(figsize=(10, 4))

    for label, df in curves.items():
        if df.empty:
            continue
        ax.plot(
            pd.to_datetime(df["date"]),
            df["account_value"],
            label=label,
        )

    ax.set_xlabel("Date")
    ax.set_ylabel("Account Value")
    if title:
        ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path)
        plt.close()
    else:
        plt.show()



