## Quant RL (FinRL) - Minimal Pipeline

Lightweight, modular pipeline to train/evaluate a trading agent with FinRL + SB3. Config-driven via YAML, clean package layout, and a minimal notebook for end-to-end runs.

### Setup
Use a dedicated environment for the FinRL stack (Gym 0.21 + SB3 1.8):
```
conda create -n finrl python=3.10 -y
conda activate finrl
pip install -r requirements-finrl.txt
```

Alternatively (not recommended to mix stacks), there is a generic stack in `requirements.txt`.

### Config
- Default config lives at `configs/default.yaml`.
- Code loads config as: YAML overrides > typed defaults (dataclass schema).
- Programmatic access:
```python
from quant.config import get_config
cfg = get_config("configs/default.yaml")  # or get_config() for defaults
```

### Run (CLI)
- Download data:
```
python scripts/download_data.py --config configs/default.yaml
```
- Compute features:
```
python scripts/compute_features.py --config configs/default.yaml
```
- Train + evaluate:
```
python scripts/train.py --config configs/default.yaml
```
This runs: YahooDownloader → FeatureEngineer → train PPO on FinRL StockTradingEnv → evaluate on test set and print metrics.

### Run (Notebook)
Use the minimal notebook for quick end-to-end checks:
- `train.ipynb` (imports pipeline APIs, trains, evaluates, and plots account value).

### Project Layout
```
configs/
  default.yaml               # experiment config (YAML)
quant/
  config/
    schema.py                # typed config schema + defaults (dataclasses)
    loader.py                # load_config(), get_config()
    __init__.py              # exports
  data/
    fetch.py                 # YahooDownloader wrappers
    preprocess.py            # FeatureEngineer + data_split helpers
    __init__.py
  envs/
    finrl_env.py             # build_env_kwargs(), create_env()
    __init__.py
  evaluation/
    finrl_eval.py            # evaluate_finrl()
    __init__.py
  training/
    ppo_train.py             # train_ppo_finrl()
scripts/
  download_data.py           # CLI: download raw data
  compute_features.py        # CLI: compute/preview features
  train.py                   # CLI: end-to-end train + evaluate
train.ipynb                   # minimal end-to-end pipeline
```

### Notes
- Do not mix RL stacks in one environment. Prefer `requirements-finrl.txt` for this project.
- Gym 0.21 / FinRL typically require Python 3.9–3.10.
- Training uses raw FinRL `StockTradingEnv` (no manual DummyVecEnv). Evaluation is Gym/Gymnasium compatible.

## Quant Project Structure

This repository refactors the original Jupyter notebook into a standard Python package layout while keeping the logic identical.

### Layout
```
quant/
  config.py                   # Data/env/train configs
  data/yfinance_loader.py     # yfinance download + column handling
  features/indicators.py      # returns/log-returns/vol, RSI/EMA/MACD (pandas-ta)
  envs/trading_env.py         # Gymnasium TradingEnv (same logic as notebook)
  training/ppo_train.py       # SB3 PPO training helper
  utils/preprocessing.py      # general preprocessing helpers
  utils/plotting.py           # quick plots
scripts/
  download_data.py            # CLI: download & preview
  compute_features.py         # CLI: compute features & preview
  train.py                    # CLI: end-to-end train PPO
notebooks/
  lesson1.ipynb               # Your original notebook (optional to move here)
```

### Quickstart
1) Create environment and install
```
conda create -n quant python=3.11 -y
conda activate quant
pip install -r requirements.txt
```
2) Download & compute features
```
python scripts/download_data.py
python scripts/compute_features.py
```
3) Train PPO (optional; requires stable-baselines3)
```
pip install -U "stable-baselines3[extra]" shimmy tensorboard
python scripts/train.py
```

### Notes
- yfinance `auto_adjust=True` means `Close` is adjusted; otherwise use `Adj Close`.
- Indicators are computed with pandas-ta to match standard definitions.
- The environment normalizes EMAs by price and scales RSI to [0,1], as in the notebook.


