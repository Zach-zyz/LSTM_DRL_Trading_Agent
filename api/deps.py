"""Shared FastAPI dependencies: cached config loading, path resolution."""

from __future__ import annotations

import os
import sys
from functools import lru_cache

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import AppConfig, load_config

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@lru_cache
def get_config() -> AppConfig:
    return load_config(os.path.join(REPO_ROOT, "config", "model.yaml"))


def resolve_path(*parts: str) -> str:
    return os.path.join(REPO_ROOT, *parts)


def features_parquet_path(cfg: AppConfig) -> str:
    return resolve_path(cfg.data["features_dir"], "features_labeled.parquet")


def dataset_metadata_path(cfg: AppConfig) -> str:
    return resolve_path(cfg.paths["models_dir"], "dataset_metadata.json")


def reports_dir(cfg: AppConfig) -> str:
    return resolve_path(cfg.paths["reports_dir"])
