import glob
import os

from fastapi import APIRouter, Depends, HTTPException

from api.deps import dataset_metadata_path, features_parquet_path, get_config, reports_dir
from api.schemas import ConfigResponse, HealthResponse
from src.config import AppConfig

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health(cfg: AppConfig = Depends(get_config)) -> HealthResponse:
    reports_found = sorted(
        os.path.basename(p) for p in glob.glob(os.path.join(reports_dir(cfg), "baseline_val_*.json"))
    )
    return HealthResponse(
        status="ok",
        features_file_found=os.path.exists(features_parquet_path(cfg)),
        reports_found=reports_found,
        dataset_metadata_found=os.path.exists(dataset_metadata_path(cfg)),
    )


@router.get("/config", response_model=ConfigResponse)
def get_config_endpoint(cfg: AppConfig = Depends(get_config)) -> ConfigResponse:
    try:
        return ConfigResponse(
            symbol=cfg.symbol,
            interval=cfg.interval,
            timezone=cfg.timezone,
            lookback_bars=cfg.labeling.lookback_bars,
            forecast_bars=cfg.labeling.forecast_bars,
            trend_delta=cfg.labeling.trend_delta,
            opposite_delta=cfg.labeling.opposite_delta,
            label_map=cfg.labeling.label_map,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"config/model.yaml not found or invalid: {e}")
