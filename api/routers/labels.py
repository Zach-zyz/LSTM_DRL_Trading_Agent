import os

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query

from api.deps import features_parquet_path, get_config
from api.routers.candles import _parse_time_param
from api.schemas import LabelMarker, LabelsResponse
from src.config import AppConfig

router = APIRouter()

NOT_FOUND_DETAIL = "features_labeled.parquet not found — run scripts/run_build_features.py first"


@router.get("/labels", response_model=LabelsResponse)
def get_labels(
    start: str | None = Query(default=None),
    end: str | None = Query(default=None),
    limit: int = Query(default=20000, le=200000),
    cfg: AppConfig = Depends(get_config),
) -> LabelsResponse:
    path = features_parquet_path(cfg)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail=NOT_FOUND_DETAIL)

    df = pd.read_parquet(path, columns=["timestamp", "label", "label_name", "barrier_touch_bar"])

    start_ts = _parse_time_param(start)
    end_ts = _parse_time_param(end)
    if start_ts is not None:
        df = df[df["timestamp"] >= start_ts]
    if end_ts is not None:
        df = df[df["timestamp"] <= end_ts]

    df = df.dropna(subset=["label", "label_name"]).sort_values("timestamp").head(limit)

    labels = [
        LabelMarker(
            time=int(row.timestamp.timestamp()),
            label=int(row.label),
            label_name=row.label_name,
            barrier_touch_bar=int(row.barrier_touch_bar) if pd.notna(row.barrier_touch_bar) else -1,
        )
        for row in df.itertuples(index=False)
    ]

    return LabelsResponse(count=len(labels), labels=labels)
