import os
from datetime import datetime, timezone

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query

from api.deps import features_parquet_path, get_config
from api.schemas import Candle, CandlesResponse
from src.config import AppConfig

router = APIRouter()

NOT_FOUND_DETAIL = "features_labeled.parquet not found — run scripts/run_build_features.py first"


def _parse_time_param(value: str | None) -> pd.Timestamp | None:
    if value is None:
        return None
    try:
        # accept unix seconds or ISO8601
        if value.isdigit():
            return pd.Timestamp(int(value), unit="s", tz="UTC")
        return pd.Timestamp(value, tz="UTC") if pd.Timestamp(value).tzinfo is None else pd.Timestamp(value)
    except Exception:
        raise HTTPException(status_code=400, detail=f"Invalid time parameter: {value}")


@router.get("/candles", response_model=CandlesResponse)
def get_candles(
    start: str | None = Query(default=None),
    end: str | None = Query(default=None),
    limit: int = Query(default=20000, le=200000),
    cfg: AppConfig = Depends(get_config),
) -> CandlesResponse:
    path = features_parquet_path(cfg)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail=NOT_FOUND_DETAIL)

    df = pd.read_parquet(path, columns=["timestamp", "open", "high", "low", "close"])

    start_ts = _parse_time_param(start)
    end_ts = _parse_time_param(end)
    if start_ts is not None:
        df = df[df["timestamp"] >= start_ts]
    if end_ts is not None:
        df = df[df["timestamp"] <= end_ts]

    df = df.sort_values("timestamp").head(limit)

    candles = [
        Candle(
            time=int(row.timestamp.timestamp()),
            open=float(row.open),
            high=float(row.high),
            low=float(row.low),
            close=float(row.close),
        )
        for row in df.itertuples(index=False)
    ]

    return CandlesResponse(
        symbol=cfg.symbol,
        interval=cfg.interval,
        count=len(candles),
        start=candles[0].time if candles else None,
        end=candles[-1].time if candles else None,
        candles=candles,
    )
