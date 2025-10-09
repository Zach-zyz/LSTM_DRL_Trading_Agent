# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is an **LSTM + Deep Reinforcement Learning Trading Agent** for XAUUSD (Gold vs USD) trading on 5-minute K-line data. The system combines Long Short-Term Memory networks with deep reinforcement learning algorithms to learn optimal trading strategies across multiple timeframes.

## Project Architecture

Based on the project specification PDF, the system follows this workflow:

1. **Data Acquisition & Preprocessing** → 2. **LSTM Feature Extraction** → 3. **RL Environment Definition** → 4. **RL Training** → 5. **Evaluation & Visualization**

### Core Components

- **Data Layer** (`data/`): Fetches XAUUSD 5-minute K-line data via Twelve Data API
  - `data_fetcher.py`: Main data acquisition module using Twelve Data API
  - Handles OHLCV data fetching, validation, and persistence
  - Note: XAU/USD forex pairs don't provide volume data (filled with 0)

- **Environment Layer** (planned): OpenAI Gym-style trading environment
  - State space: Market features (OHLC, technical indicators) + position info + account balance
  - Action space: Discrete actions (Buy/Sell/Hold) or continuous position sizing
  - Reward function: Profit/loss based on position × price change

- **Model Layer** (planned): LSTM-integrated RL networks
  - LSTM layers embedded in policy/value networks to capture temporal dependencies
  - Supports multiple timeframes (5min, 15min, 30min, 1h) via resampling

- **Training Layer** (planned): RL algorithm implementation
  - Target algorithms: DQN, DDPG, PPO, A3C (PPO recommended for stability)
  - Framework: PyTorch + Stable-Baselines3

## Development Setup

### API Configuration

**Twelve Data API Key** is required for data fetching:

```bash
# Method 1: Environment variable (recommended)
export TWELVE_DATA_API_KEY="your_api_key_here"

# Method 2: .env file (already configured)
# Edit .env file in project root
echo "TWELVE_DATA_API_KEY=your_key" > .env
```

Get your free API key at: https://twelvedata.com/

### Dependencies

```bash
# Core dependencies
pip install twelvedata pandas numpy python-dotenv

# Planned dependencies for RL training
pip install torch stable-baselines3 gym matplotlib ta-lib
```

### Running Data Fetcher

```bash
# Fetch XAUUSD data (default: 5min interval, 5000 data points)
python data/data_fetcher.py

# Data will be saved to: data/XAUUSD_5min.csv
```

## Key Implementation Notes

### Data Fetcher (`data/data_fetcher.py`)

- **API Source**: Twelve Data API (replaced yfinance for better forex data)
- **Symbol Format**: `XAU/USD` (not `XAUUSD=X` or `GC=F`)
- **Volume Handling**: XAU/USD doesn't provide volume data; system fills with 0
- **Intervals Supported**: 1min, 5min, 15min, 30min, 1h, 1day
- **Output Limit**: Max 5000 data points per request (API limitation)
- **Date Range**: Can specify `start_date` and `end_date` (YYYY-MM-DD format)

**Class Structure**:
```python
XAUUSDDataFetcher(api_key=None)  # Reads from env if not provided
├── fetch_twelvedata_data()       # Main data fetching method
├── fetch_manual_data()            # Load from local CSV
├── fetch_data()                   # Unified interface
├── _validate_data()               # Data quality checks
└── save_data()                    # Persist to CSV
```

### Multi-Timeframe Feature Engineering (Planned)

Use pandas `resample()` to generate higher timeframes from 5-minute data:
- 15min: Aggregate every 3 bars
- 30min: Aggregate every 6 bars
- 1h: Aggregate every 12 bars

### Technical Indicators (Planned)

Recommended libraries: `TA-Lib` or `pandas_ta`

Common indicators to implement:
- Trend: MA, EMA, MACD
- Momentum: RSI, CCI
- Volatility: Bollinger Bands, ATR

### LSTM Integration Strategy

Per project specs, **embed LSTM directly into policy network** (not as separate feature extractor):
- LSTM receives current market features at each timestep
- Hidden states carry historical "memory"
- Used in RecurrentPPO or custom DQN with LSTM layers
- Control sequence length to prevent gradient issues

### RL Algorithm Selection

**Recommended**: PPO (Proximal Policy Optimization)
- Best stability and ease of tuning
- Works with both discrete and continuous actions
- Use `stable-baselines3`'s `RecurrentPPO` for LSTM support

**Alternatives**:
- DQN: Simple baseline for discrete actions (Buy/Sell/Hold)
- DDPG: For continuous position sizing (requires more tuning)
- A3C: Multi-threaded training (complex implementation)

## Project Specification Reference

Key sections from `基于 LSTM + 深度强化学习的 XAUUSD 交易代理系统项目流程.pdf`:

1. **Data Requirements**: 5-minute XAUUSD K-line with OHLCV, multi-timeframe aggregation, technical indicators, normalization
2. **LSTM Role**: Embedded in policy network to capture temporal patterns
3. **State Space**: Market features (multi-timeframe OHLC + indicators) + position + account balance
4. **Action Space**: Discrete (Buy/Sell/Hold) or continuous position sizing
5. **Reward Function**: Position × (Price_t - Price_{t-1})
6. **Evaluation Metrics**: Cumulative returns, Sharpe ratio, max drawdown, win rate, profit factor

## Common Issues

### Data Fetcher Volume Error

**Problem**: `KeyError: 'volume'` when fetching XAU/USD data

**Cause**: Forex pairs don't provide volume data from Twelve Data API

**Solution**: Already handled in code - volume column is filled with 0 if missing (lines 93-103 in data_fetcher.py)

### API Rate Limits

Free tier: 8 API calls/minute, 800 calls/day

If hitting limits, reduce `outputsize` or use date ranges to fetch in batches.

## Next Development Steps

Based on project specification, implement in this order:

1. ✅ **Data Fetcher**: Complete (using Twelve Data)
2. **Feature Engineering**: Add technical indicators and multi-timeframe resampling
3. **Trading Environment**: Create Gym environment (`env/xau_trading_env.py`)
4. **LSTM Policy Network**: Build PyTorch model with LSTM layers
5. **RL Training Loop**: Integrate with Stable-Baselines3
6. **Evaluation Module**: Backtest metrics and visualization

## Environment Variables

- `TWELVE_DATA_API_KEY`: Twelve Data API key for market data
- `CLAUDE_CONFIG_DIR`: Claude Code configuration directory (optional)
