from typing import Dict, Callable
from quant.baselines.buy_and_hold import buy_and_hold 

BASELINE_REGISTRY: Dict[str, Callable] = {
    "buy_and_hold": buy_and_hold,
}