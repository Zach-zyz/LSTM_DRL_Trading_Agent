## Rule-Based Strategy Framework

This project now has a small, industrial-style framework for hand-written
strategies that reuses the existing FinRL data pipeline and evaluation tools.

The goal: make it easy to prototype swing / indicator-based rules, backtest
them, and compare against PPO and Buy & Hold.

---

## 1. High-Level Architecture

- Data / Features:
  - `quant/data/fetch.py` – download raw OHLCV data via FinRL utilities.
  - `quant/data/preprocess.py` – add technical indicators (MACD, RSI, etc.).
- Config:
  - `quant/config/schema.py` – `StrategyConfig` drives which strategy to run.
  - YAMLs in `configs/*.yaml` – define universe, dates, and `strategy:` block.
- Strategies:
  - `quant/strategies/` – where you put your rule-based strategies.
  - `quant/strategies/registry.py` – registry + decorator.
- Backtest:
  - `quant/backtest/engine.py` – generic backtest on (prices, positions).
- Scripts:
  - `scripts/run_strategy.py` – CLI entrypoint to run a strategy end‑to‑end.

The RL (PPO) pipeline (`scripts/train.py`, `scripts/evaluate.py`) and the
strategy pipeline share the same data/config path, so you can compare results
fairly.

---

## 2. Config: `strategy` Section

In `quant/config/schema.py` we added:

```python
@dataclass
class StrategyConfig:
    strategy_name: str = ""          # e.g. "ema_crossover"
    strategy_params: Dict[str, Any] = field(default_factory=dict)

@dataclass
class Config:
    ...
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
```

Example in `configs/TSLA.yaml`:

```yaml
strategy:
  strategy_name: "ema_crossover"  # which strategy to run from STRATEGY_REGISTRY
  strategy_params:
    # TODO: fill these in when you implement the strategy
    # fast_window: 10
    # slow_window: 30
```

You can override `strategy_name` from the CLI of `run_strategy.py`, but the
recommended way is to keep everything in YAML for reproducibility.

---

## 3. Strategy Interface & Registry

### 3.1 Registry

`quant/strategies/registry.py` defines:

```python
StrategyFn = Callable[[pd.DataFrame, Dict], pd.DataFrame]

STRATEGY_REGISTRY: Dict[str, StrategyFn] = {}

def register_strategy(name: str):
    def decorator(fn: StrategyFn) -> StrategyFn:
        STRATEGY_REGISTRY[name] = fn
        return fn
    return decorator
```

### 3.2 Expected Strategy Signature

Each strategy should look like:

```python
@register_strategy("your_strategy_name")
def run_your_strategy(data: pd.DataFrame, params: Dict) -> pd.DataFrame:
    """
    data:
      - long-form DataFrame after feature_engineer()
      - columns at least: ["date", "tic", "close", ...indicators]

    params:
      - dict of hyper‑parameters from config.strategy.strategy_params

    returns:
      - long-form DataFrame with columns:
          ["date", "tic", "position"]
        where `position` is the desired number of shares to hold at the end
        of each day (can be negative if you support shorting).
    """
    ...
    return positions_df
```

`positions_df` is what the backtest engine consumes.

---

## 4. Example Skeleton: `ema_crossover`

File: `quant/strategies/ema_crossover.py`

```python
@register_strategy("ema_crossover")
def run_ema_crossover(data: pd.DataFrame, params: Dict) -> pd.DataFrame:
    df = data.copy().sort_values(["date", "tic"])

    # TODO: implement your EMA calculation or reuse existing columns.
    # Example (if computing here):
    # fast_window = params.get("fast_window", 10)
    # slow_window = params.get("slow_window", 30)
    # df["ema_fast"] = df.groupby("tic")["close"].transform(
    #     lambda x: x.ewm(span=fast_window).mean()
    # )
    # df["ema_slow"] = df.groupby("tic")["close"].transform(
    #     lambda x: x.ewm(span=slow_window).mean()
    # )
    #
    # TODO: define entry/exit rules based on ema_fast / ema_slow and write
    # positions into a new column.

    positions = df[["date", "tic"]].copy()
    positions["position"] = 0.0  # TODO: replace with real signal logic
    return positions
```

Where to write logic:
- EMA / indicator calculations: **inside the strategy**, or rely on
  `feature_engineer` to pre‑compute columns.
- Entry/exit & position sizing: set `positions["position"]` accordingly.

---

## 5. Backtest Engine

File: `quant/backtest/engine.py`

Core function:

```python
def run_backtest(
    prices_df: pd.DataFrame,
    positions_df: pd.DataFrame,
    initial_capital: float,
    transaction_cost_pct: float = 0.0,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    ...
```

**Inputs**
- `prices_df`:
  - long-form: `["date", "tic", "close"]`
- `positions_df`:
  - long-form: `["date", "tic", "position"]`
  - `position` = target number of shares to hold at end of that day.
- `initial_capital`: starting cash (usually from `cfg.finrl.initial_capital`).
- `transaction_cost_pct`: proportional cost on traded notional.

**Backtest Logic (simplified)**
- For each date:
  - compute `delta_shares = target_pos - current_holdings`
  - trade at close price:
    - trade value = `delta_shares * price`
    - cost = `|trade value| * transaction_cost_pct`
  - update `cash` and `holdings`
  - portfolio value = `cash + sum(holdings * price)`
- Record an equity curve `df_perf[date, account_value]`.
- Compute metrics: `final_account_value`, `total_return`, `sharpe`,
  `max_drawdown`, `num_steps`.

Extension points (TODOs for the future):
- leverage / margin / shorting constraints
- slippage and market impact models
- weight‑based positions instead of shares

---

## 6. Running a Strategy End‑to‑End

Script: `scripts/run_strategy.py`

Example:

```bash
export PYTHONPATH=$PYTHONPATH:.
python scripts/run_strategy.py --config configs/TSLA.yaml
```

What this does:
1. Load YAML config (`cfg = get_config(config_path)`).
2. Determine `strategy_name` and `strategy_params` from `cfg.strategy`.
3. Download & preprocess data:
   - `download_from_config(cfg.finrl)`
   - `feature_engineer(...)`
   - `split_train_test(...)` → use **test set** as backtest period.
4. Call the strategy:
   - `positions_df = strategy_fn(test_df, strategy_params)`
5. Run backtest:
   - `df_perf, metrics = run_backtest(prices_df, positions_df, ...)`
6. Print metrics and save equity curve to:
   - `plots/strategy_<strategy_name>_<config_basename>.png`

You can override the strategy from CLI:

```bash
python scripts/run_strategy.py --config configs/TSLA.yaml --strategy ema_crossover
```

---

## 7. Comparing with PPO / Buy & Hold

For visual comparison in a notebook, use:

```python
from quant.evaluation.compare import plot_equity_curves

curves = {
    "ppo": df_ppo,               # from evaluate_finrl
    "buy_and_hold": df_bh,       # from run_baseline / buy_and_hold
    "ema_crossover": df_strategy # from run_backtest
}

plot_equity_curves(curves, output_path="plots/compare_tsla.png")
```

This lets you see, on the same chart, how your hand‑written strategy performs
relative to the RL agent and a simple baseline.

---

## 8. Workflow Summary

1. **Design rule idea** (e.g. EMA cross, RSI swing, volatility breakout).
2. **Implement strategy** in `quant/strategies/*.py` and register it.
3. **Configure** `strategy_name` + `strategy_params` in YAML.
4. **Run backtest** via `scripts/run_strategy.py`.
5. **Compare** results with PPO & Buy & Hold using `compare.plot_equity_curves`.
6. 根据表现再反推：
   - 如何改进 Reward / Env 设计，让 RL 学到类似或更强的行为。


