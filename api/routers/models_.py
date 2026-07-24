import glob
import json
import os

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException

from api.deps import dataset_metadata_path, features_parquet_path, get_config, reports_dir
from api.schemas import (
    ClassificationReportOut,
    DatasetMetadataOut,
    DatasetSummaryResponse,
    ModelReportEntry,
    ModelsResponse,
)
from src.config import AppConfig

router = APIRouter()


@router.get("/models", response_model=ModelsResponse)
def get_models(cfg: AppConfig = Depends(get_config)) -> ModelsResponse:
    pattern = os.path.join(reports_dir(cfg), "baseline_val_*.json")
    entries: list[ModelReportEntry] = []

    for path in sorted(glob.glob(pattern)):
        filename = os.path.basename(path)
        model_name = filename[len("baseline_val_"):-len(".json")]
        with open(path) as f:
            report_dict = json.load(f)
        entries.append(
            ModelReportEntry(
                model_name=model_name,
                split="val",
                report=ClassificationReportOut.model_validate(report_dict),
            )
        )

    return ModelsResponse(label_map=cfg.labeling.label_map, models=entries)


@router.get("/dataset-summary", response_model=DatasetSummaryResponse)
def get_dataset_summary(cfg: AppConfig = Depends(get_config)) -> DatasetSummaryResponse:
    meta_path = dataset_metadata_path(cfg)
    if not os.path.exists(meta_path):
        raise HTTPException(
            status_code=404,
            detail="dataset_metadata.json not found — run scripts/run_build_features.py first",
        )

    with open(meta_path) as f:
        metadata_dict = json.load(f)
    metadata = DatasetMetadataOut.model_validate(metadata_dict)

    features_path = features_parquet_path(cfg)
    if not os.path.exists(features_path):
        raise HTTPException(
            status_code=404,
            detail="features_labeled.parquet not found — run scripts/run_build_features.py first",
        )

    label_col = pd.read_parquet(features_path, columns=["label_name"])["label_name"].dropna()
    counts = label_col.value_counts()
    total = int(counts.sum())

    class_balance = {name: int(count) for name, count in counts.items()}
    class_balance_pct = {name: (count / total * 100.0 if total else 0.0) for name, count in class_balance.items()}

    return DatasetSummaryResponse(
        metadata=metadata,
        class_balance=class_balance,
        class_balance_pct=class_balance_pct,
    )
