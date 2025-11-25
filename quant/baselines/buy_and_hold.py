import pandas as pd
from typing import Dict

def buy_and_hold(
    test_df: pd.DataFrame, 
    initial_amount: float, 
    env_kwargs: Dict,
) -> pd.DataFrame:
    """
    Buy and hold strategy (Equal Weight Portfolio).
    Splits initial_amount equally among all unique tickers in test_df.
    """
    # 1. Get unique dates and tickers
    df = test_df.copy()
    unique_tickers = df["tic"].unique()
    
    # 2. Allocate capital equally
    capital_per_stock = initial_amount / len(unique_tickers)
    
    # 3. Calculate shares for each ticker based on their FIRST available price
    holdings = {}
    for tic in unique_tickers:
        tic_data = df[df["tic"] == tic].sort_values("date")
        if not tic_data.empty:
            initial_price = tic_data.iloc[0]["close"]
            if initial_price > 0:
                shares = capital_per_stock / initial_price
                holdings[tic] = shares
            else:
                holdings[tic] = 0
    
    # 4. Calculate daily portfolio value
    # Pivot so we have dates as index and tickers as columns
    pivot_df = df.pivot(index="date", columns="tic", values="close")
    pivot_df = pivot_df.fillna(method="ffill").fillna(method="bfill") # Handle missing data
    
    # Multiply price * shares for each stock
    for tic, shares in holdings.items():
        if tic in pivot_df.columns:
            pivot_df[tic] = pivot_df[tic] * shares
            
    # Sum across all stocks to get total account value
    account_values = pivot_df.sum(axis=1)
    
    # 5. Format result
    result_df = pd.DataFrame({
        "date": account_values.index,
        "account_value": account_values.values,
        "strategy_name": "buy_and_hold"
    }).reset_index(drop=True)
    
    return result_df
