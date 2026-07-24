"""Load and validate config/model.yaml into typed config objects."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import yaml

VALID_TARGET_MODES = {"fixed_price", "atr_multiple"}
VALID_BOUNDARY_OPERATORS = {"gte", "gt"}
VALID_SAME_BAR_RULES = {"neutral"}
VALID_SCALING_METHODS = {"standard", "robust"}
VALID_LOSS_TYPES = {"cross_entropy", "class_weighted", "focal"}
VALID_CLASS_WEIGHT_MODES = {"inverse_frequency", "sqrt_balanced"}
VALID_EARLY_STOPPING_METRICS = {"macro_f1", "balanced_accuracy"}


@dataclass
class LabelingConfig:
    lookback_bars: int
    forecast_bars: int
    target_mode: str
    trend_delta: float
    opposite_delta: float
    boundary_operator: str
    same_bar_ambiguity_rule: str
    label_map: dict[str, int]


@dataclass
class SplitConfig:
    train_ratio: float
    val_ratio: float
    test_ratio: float
    embargo_bars: Optional[int]


@dataclass
class LSTMConfig:
    random_seed: int
    hidden_size: int
    num_layers: int
    dropout: float
    batch_size: int
    learning_rate: float
    weight_decay: float
    decision_threshold: float
    loss: str
    class_weight_mode: str
    label_smoothing: float
    focal_gamma: float
    max_epochs: int
    early_stopping_patience: int
    early_stopping_metric: str
    history_filename: str


@dataclass
class AppConfig:
    symbol: str
    interval: str
    timezone: str
    data: dict[str, Any]
    labeling: LabelingConfig
    features: dict[str, Any]
    split: SplitConfig
    scaling: dict[str, Any]
    baselines: dict[str, Any]
    lstm: LSTMConfig
    paths: dict[str, Any]
    raw: dict[str, Any] = field(repr=False, default_factory=dict)


def _validate(cfg: AppConfig) -> None:
    ratio_sum = cfg.split.train_ratio + cfg.split.val_ratio + cfg.split.test_ratio
    if abs(ratio_sum - 1.0) > 1e-9:
        raise ValueError(f"split ratios must sum to 1.0, got {ratio_sum}")

    if cfg.labeling.target_mode not in VALID_TARGET_MODES:
        raise ValueError(f"labeling.target_mode must be one of {VALID_TARGET_MODES}")
    if cfg.labeling.target_mode != "fixed_price":
        raise NotImplementedError("only target_mode='fixed_price' is implemented")

    if cfg.labeling.boundary_operator not in VALID_BOUNDARY_OPERATORS:
        raise ValueError(f"labeling.boundary_operator must be one of {VALID_BOUNDARY_OPERATORS}")

    if cfg.labeling.same_bar_ambiguity_rule not in VALID_SAME_BAR_RULES:
        raise ValueError(f"labeling.same_bar_ambiguity_rule must be one of {VALID_SAME_BAR_RULES}")

    if cfg.scaling.get("method") not in VALID_SCALING_METHODS:
        raise ValueError(f"scaling.method must be one of {VALID_SCALING_METHODS}")

    if set(cfg.labeling.label_map.values()) != {0, 1, 2}:
        raise ValueError("labeling.label_map must map to exactly {0, 1, 2}")

    if cfg.labeling.opposite_delta >= cfg.labeling.trend_delta:
        raise ValueError("labeling.opposite_delta must be strictly less than labeling.trend_delta")

    if cfg.lstm.loss not in VALID_LOSS_TYPES:
        raise ValueError(f"lstm.loss must be one of {VALID_LOSS_TYPES}")
    if cfg.lstm.class_weight_mode not in VALID_CLASS_WEIGHT_MODES:
        raise ValueError(f"lstm.class_weight_mode must be one of {VALID_CLASS_WEIGHT_MODES}")
    if cfg.lstm.early_stopping_metric not in VALID_EARLY_STOPPING_METRICS:
        raise ValueError(f"lstm.early_stopping_metric must be one of {VALID_EARLY_STOPPING_METRICS}")
    if cfg.lstm.num_layers < 1:
        raise ValueError("lstm.num_layers must be >= 1")
    if not (0.0 <= cfg.lstm.dropout < 1.0):
        raise ValueError("lstm.dropout must be in [0.0, 1.0)")
    if not (0.0 <= cfg.lstm.label_smoothing < 1.0):
        raise ValueError("lstm.label_smoothing must be in [0.0, 1.0)")
    if not (0.0 <= cfg.lstm.decision_threshold <= 1.0):
        raise ValueError("lstm.decision_threshold must be in [0.0, 1.0]")


def load_config(path: str = "config/model.yaml") -> AppConfig:
    with open(path, "r") as f:
        raw = yaml.safe_load(f)

    labeling = LabelingConfig(**raw["labeling"])
    split = SplitConfig(**raw["split"])
    lstm = LSTMConfig(**raw["lstm"])

    cfg = AppConfig(
        symbol=raw["symbol"],
        interval=raw["interval"],
        timezone=raw["timezone"],
        data=raw["data"],
        labeling=labeling,
        features=raw["features"],
        split=split,
        scaling=raw["scaling"],
        baselines=raw["baselines"],
        lstm=lstm,
        paths=raw["paths"],
        raw=raw,
    )
    _validate(cfg)
    return cfg
