"""Pydantic response models. ClassificationReportOut/DatasetMetadataOut mirror the
dataclasses in src/evaluate.py and src/dataset.py verbatim (field names + types) —
they validate already-serialized JSON produced by those dataclasses, so src/ remains
the single source of truth for shape; a field mismatch fails loudly at request time."""

from __future__ import annotations

from pydantic import BaseModel


class ClassificationReportOut(BaseModel):
    confusion_matrix: list
    per_class_precision: dict
    per_class_recall: dict
    per_class_f1: dict
    macro_f1: float
    balanced_accuracy: float
    accuracy: float
    support: dict


class DatasetMetadataOut(BaseModel):
    feature_columns: list[str]
    label_map: dict[str, int]
    scaler_method: str
    indicator_params: dict
    train_date_range: tuple[str, str]
    val_date_range: tuple[str, str]
    test_date_range: tuple[str, str]
    embargo_bars: int
    lookback_bars: int
    forecast_bars: int
    created_at: str


class Candle(BaseModel):
    time: int  # unix seconds (UTC), lightweight-charts UTCTimestamp
    open: float
    high: float
    low: float
    close: float


class LabelMarker(BaseModel):
    time: int
    label: int
    label_name: str
    barrier_touch_bar: int


class CandlesResponse(BaseModel):
    symbol: str
    interval: str
    count: int
    start: int | None
    end: int | None
    candles: list[Candle]


class LabelsResponse(BaseModel):
    count: int
    labels: list[LabelMarker]


class ModelReportEntry(BaseModel):
    model_name: str
    split: str
    report: ClassificationReportOut


class ModelsResponse(BaseModel):
    label_map: dict[str, int]
    models: list[ModelReportEntry]


class DatasetSummaryResponse(BaseModel):
    metadata: DatasetMetadataOut
    class_balance: dict[str, int]
    class_balance_pct: dict[str, float]


class ConfigResponse(BaseModel):
    symbol: str
    interval: str
    timezone: str
    lookback_bars: int
    forecast_bars: int
    trend_delta: float
    opposite_delta: float
    label_map: dict[str, int]


class HealthResponse(BaseModel):
    status: str
    features_file_found: bool
    reports_found: list[str]
    dataset_metadata_found: bool
