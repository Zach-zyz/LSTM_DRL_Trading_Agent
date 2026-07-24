import copy

import pytest
import yaml

from src.config import AppConfig, LSTMConfig, LabelingConfig, SplitConfig, _validate, load_config


def test_lstm_config_loads_with_expected_defaults():
    cfg = load_config()
    assert cfg.lstm.hidden_size == 64
    assert cfg.lstm.num_layers == 1
    assert cfg.lstm.loss == "class_weighted"
    assert cfg.lstm.class_weight_mode == "sqrt_balanced"
    assert cfg.lstm.label_smoothing == 0.02
    assert cfg.lstm.early_stopping_metric == "macro_f1"


def _make_cfg_with_lstm_overrides(**overrides) -> AppConfig:
    with open("config/model.yaml") as f:
        raw = yaml.safe_load(f)
    raw = copy.deepcopy(raw)
    raw["lstm"].update(overrides)

    labeling = LabelingConfig(**raw["labeling"])
    split = SplitConfig(**raw["split"])
    lstm = LSTMConfig(**raw["lstm"])
    cfg = AppConfig(
        symbol=raw["symbol"], interval=raw["interval"], timezone=raw["timezone"],
        data=raw["data"], labeling=labeling, features=raw["features"], split=split,
        scaling=raw["scaling"], baselines=raw["baselines"], lstm=lstm, paths=raw["paths"], raw=raw,
    )
    return cfg


def test_invalid_loss_type_raises():
    cfg = _make_cfg_with_lstm_overrides(loss="not_a_real_loss")
    with pytest.raises(ValueError):
        _validate(cfg)


def test_invalid_class_weight_mode_raises():
    cfg = _make_cfg_with_lstm_overrides(class_weight_mode="not_a_real_mode")
    with pytest.raises(ValueError):
        _validate(cfg)


def test_invalid_early_stopping_metric_raises():
    cfg = _make_cfg_with_lstm_overrides(early_stopping_metric="not_a_real_metric")
    with pytest.raises(ValueError):
        _validate(cfg)


def test_invalid_num_layers_raises():
    cfg = _make_cfg_with_lstm_overrides(num_layers=0)
    with pytest.raises(ValueError):
        _validate(cfg)


def test_invalid_dropout_raises():
    cfg = _make_cfg_with_lstm_overrides(dropout=1.0)
    with pytest.raises(ValueError):
        _validate(cfg)


def test_invalid_label_smoothing_raises():
    cfg = _make_cfg_with_lstm_overrides(label_smoothing=1.5)
    with pytest.raises(ValueError):
        _validate(cfg)


def test_invalid_decision_threshold_raises():
    cfg = _make_cfg_with_lstm_overrides(decision_threshold=1.5)
    with pytest.raises(ValueError):
        _validate(cfg)
