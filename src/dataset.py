"""Assemble features+labels, time-ordered split with purge/embargo, fit/apply scaler,
persist artifacts (scaler, metadata) for reuse in inference and later phases."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler, StandardScaler

from src.indicators import build_feature_matrix
from src.labeling import add_labels


@dataclass
class SplitIndices:
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray


def compute_split_indices(n_rows: int, split_cfg, embargo_bars: int) -> SplitIndices:
    n_train = int(np.floor(n_rows * split_cfg.train_ratio))
    n_val = int(np.floor(n_rows * split_cfg.val_ratio))

    val_start = n_train + embargo_bars
    val_end = val_start + n_val
    test_start = val_end + embargo_bars

    if test_start >= n_rows:
        raise ValueError(
            f"n_rows={n_rows} too small for split ratios "
            f"({split_cfg.train_ratio}/{split_cfg.val_ratio}/{split_cfg.test_ratio}) "
            f"with embargo_bars={embargo_bars}: test_start={test_start} >= n_rows={n_rows}"
        )

    train_idx = np.arange(0, n_train)
    val_idx = np.arange(val_start, val_end)
    test_idx = np.arange(test_start, n_rows)

    return SplitIndices(train_idx=train_idx, val_idx=val_idx, test_idx=test_idx)


def get_feature_columns(cfg) -> list[str]:
    cols = list(cfg.features["price"])

    ind_cfg = cfg.features["indicators"]
    cols.append(f"rsi_{ind_cfg['rsi']['window']}")
    cols += [f"sma_{w}" for w in ind_cfg["sma"]["windows"]]
    cols += [f"ema_{w}" for w in ind_cfg["ema"]["windows"]]
    cols += ["macd", "macd_signal", "macd_diff"]
    cols.append(f"atr_{ind_cfg['atr']['window']}")
    bb_w = ind_cfg["bollinger"]["window"]
    cols += [f"bb_mavg_{bb_w}", f"bb_hband_{bb_w}", f"bb_lband_{bb_w}", f"bb_wband_{bb_w}", f"bb_pband_{bb_w}"]
    cols.append(f"roc_{ind_cfg['roc']['window']}")

    cols += list(cfg.features["time"])
    return cols


def make_windowed_samples(feature_df: pd.DataFrame, feature_columns: list[str]) -> tuple[np.ndarray, np.ndarray, pd.Series]:
    """Phase 2 baselines use row-level features at t to predict label at t (no
    sequence window aggregation; that's Phase 3's LSTM concern)."""
    X = feature_df[feature_columns].to_numpy()
    y = feature_df["label"].to_numpy()
    timestamps = feature_df["timestamp"]
    return X, y, timestamps


def make_sequence_samples(
    split_df: pd.DataFrame,
    feature_columns: list[str],
    scaler,
    lookback_bars: int,
) -> tuple[np.ndarray, np.ndarray, pd.Series]:
    """Build [n_samples, lookback_bars, n_features] sequence windows from one
    already-split, contiguous split dataframe (train_df/val_df/test_df sliced
    from feature_df via SplitIndices).

    For split-local row index i >= lookback_bars - 1, the window is rows
    [i-lookback_bars+1, i] (inclusive) and the target is the label already
    computed at row i by add_labels (which already looked forward
    t+1..t+forecast_bars) -- this function only looks backward for X.

    No cross-split leakage is possible: split_df contains only this split's
    own rows (sliced by the caller before this function ever sees it), and
    this function only uses split-local positional indices, so there is no
    code path by which a window could reach into a different split's rows.

    Returns X [n_samples, lookback_bars, len(feature_columns)], y [n_samples],
    and timestamps aligned to y (the timestamp of the last bar in each window).
    """
    if len(split_df) < lookback_bars:
        raise ValueError(
            f"split has {len(split_df)} rows, fewer than lookback_bars={lookback_bars}; "
            "cannot form even one full sequence window"
        )

    X_flat = scaler.transform(split_df[feature_columns].to_numpy())
    y_all = split_df["label"].to_numpy()
    ts_all = split_df["timestamp"].reset_index(drop=True)

    n_rows = len(split_df)
    n_samples = n_rows - lookback_bars + 1
    n_features = len(feature_columns)

    X = np.empty((n_samples, lookback_bars, n_features), dtype=np.float64)
    for out_i, row_i in enumerate(range(lookback_bars - 1, n_rows)):
        X[out_i] = X_flat[row_i - lookback_bars + 1: row_i + 1]

    y = y_all[lookback_bars - 1:]
    timestamps = ts_all.iloc[lookback_bars - 1:].reset_index(drop=True)

    return X, y, timestamps


def build_sequence_dataset(dataset: dict, cfg) -> dict:
    """Takes the dict returned by build_dataset() and produces 3D sequence
    arrays for Phase 3 -- reuses feature_df/split_idx/scaler/metadata as-is,
    does not recompute features, labels, or refit the scaler."""
    feat_df = dataset["feature_df"]
    split_idx = dataset["split_idx"]
    scaler = dataset["scaler"]
    feature_columns = dataset["metadata"].feature_columns
    lookback_bars = cfg.labeling.lookback_bars

    train_df = feat_df.iloc[split_idx.train_idx].reset_index(drop=True)
    val_df = feat_df.iloc[split_idx.val_idx].reset_index(drop=True)
    test_df = feat_df.iloc[split_idx.test_idx].reset_index(drop=True)

    X_train, y_train, ts_train = make_sequence_samples(train_df, feature_columns, scaler, lookback_bars)
    X_val, y_val, ts_val = make_sequence_samples(val_df, feature_columns, scaler, lookback_bars)
    X_test, y_test, ts_test = make_sequence_samples(test_df, feature_columns, scaler, lookback_bars)

    return {
        "X_train": X_train, "y_train": y_train, "ts_train": ts_train,
        "X_val": X_val, "y_val": y_val, "ts_val": ts_val,
        "X_test": X_test, "y_test": y_test, "ts_test": ts_test,
        "feature_columns": feature_columns,
    }


def fit_scaler(X_train: np.ndarray, method: str):
    scaler = StandardScaler() if method == "standard" else RobustScaler()
    scaler.fit(X_train)
    return scaler


def apply_scaler(scaler, X: np.ndarray) -> np.ndarray:
    return scaler.transform(X)


@dataclass
class DatasetMetadata:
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


def save_dataset_artifacts(scaler, metadata: DatasetMetadata, models_dir: str) -> None:
    os.makedirs(models_dir, exist_ok=True)
    joblib.dump(scaler, os.path.join(models_dir, "scaler.joblib"))
    with open(os.path.join(models_dir, "dataset_metadata.json"), "w") as f:
        json.dump(asdict(metadata), f, indent=2)


def build_dataset(processed_df: pd.DataFrame, cfg) -> dict:
    feat_df = build_feature_matrix(processed_df, cfg)
    feat_df = add_labels(feat_df, cfg)

    feature_columns = get_feature_columns(cfg)

    # Drop rows with NaN in any feature column (warm-up) or NaN label (tail, no full future window).
    valid_mask = feat_df[feature_columns].notna().all(axis=1) & feat_df["label"].notna()
    feat_df = feat_df[valid_mask].reset_index(drop=True)

    embargo_bars = cfg.split.embargo_bars or (cfg.labeling.lookback_bars + cfg.labeling.forecast_bars)
    split_idx = compute_split_indices(len(feat_df), cfg.split, embargo_bars)

    train_df = feat_df.iloc[split_idx.train_idx]
    val_df = feat_df.iloc[split_idx.val_idx]
    test_df = feat_df.iloc[split_idx.test_idx]

    X_train, y_train, ts_train = make_windowed_samples(train_df, feature_columns)
    X_val, y_val, ts_val = make_windowed_samples(val_df, feature_columns)
    X_test, y_test, ts_test = make_windowed_samples(test_df, feature_columns)

    scaler = fit_scaler(X_train, cfg.scaling["method"])
    X_train_scaled = apply_scaler(scaler, X_train)
    X_val_scaled = apply_scaler(scaler, X_val)
    X_test_scaled = apply_scaler(scaler, X_test)

    metadata = DatasetMetadata(
        feature_columns=feature_columns,
        label_map=cfg.labeling.label_map,
        scaler_method=cfg.scaling["method"],
        indicator_params=cfg.features["indicators"],
        train_date_range=(str(ts_train.min()), str(ts_train.max())),
        val_date_range=(str(ts_val.min()), str(ts_val.max())),
        test_date_range=(str(ts_test.min()), str(ts_test.max())),
        embargo_bars=embargo_bars,
        lookback_bars=cfg.labeling.lookback_bars,
        forecast_bars=cfg.labeling.forecast_bars,
        created_at=datetime.now(timezone.utc).isoformat(),
    )

    save_dataset_artifacts(scaler, metadata, cfg.paths["models_dir"])

    os.makedirs(cfg.data["features_dir"], exist_ok=True)
    feat_df.to_parquet(os.path.join(cfg.data["features_dir"], "features_labeled.parquet"), index=False)

    return {
        "X_train": X_train_scaled, "y_train": y_train,
        "X_val": X_val_scaled, "y_val": y_val,
        "X_test": X_test_scaled, "y_test": y_test,
        "scaler": scaler,
        "metadata": metadata,
        "feature_df": feat_df,
        "split_idx": split_idx,
    }
