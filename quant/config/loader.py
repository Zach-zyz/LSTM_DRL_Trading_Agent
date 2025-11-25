from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, Optional

import yaml
from .schema import Config


def _merge_dataclass(dc_instance, overrides: Dict[str, Any]):
    if overrides is None:
        return dc_instance
    valid_fields = set(dc_instance.__dataclass_fields__.keys())
    filtered = {k: v for k, v in overrides.items() if k in valid_fields}
    return replace(dc_instance, **filtered)


def load_config(path: str) -> Config:
    with open(path, "r") as f:
        raw = yaml.safe_load(f) or {}

    base = Config()
    data = _merge_dataclass(base.data, raw.get("data", {}))
    features = _merge_dataclass(base.features, raw.get("features", {}))
    env = _merge_dataclass(base.env, raw.get("env", {}))
    train = _merge_dataclass(base.train, raw.get("train", {}))
    finrl = _merge_dataclass(base.finrl, raw.get("finrl", {}))
    return Config(data=data, features=features, env=env, train=train, finrl=finrl)


def get_config(config_path: Optional[str] = None) -> Config:
    """
    Convenience: load from YAML when path provided, else return default dataclass Config().
    """
    if config_path:
        return load_config(config_path)
    return Config()


