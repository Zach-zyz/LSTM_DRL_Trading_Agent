"""CLI: raw -> clean -> data/processed/ -> build_dataset() -> data/features/ + models/ artifacts."""

import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd

from src.config import load_config
from src.data_cleaner import clean_ohlcv
from src.dataset import build_dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-file", default=None, help="Path to raw CSV; defaults to newest file in data/raw/")
    args = parser.parse_args()

    cfg = load_config()

    raw_file = args.raw_file
    if raw_file is None:
        candidates = sorted(glob.glob(os.path.join(cfg.data["raw_dir"], "*.csv")), key=os.path.getmtime)
        if not candidates:
            raise FileNotFoundError(f"No raw CSV files found in {cfg.data['raw_dir']}")
        raw_file = candidates[-1]

    print(f"Loading raw data from {raw_file}")
    raw_df = pd.read_csv(raw_file)
    raw_df["timestamp"] = pd.to_datetime(raw_df["timestamp"], utc=True)

    cleaned_df, report = clean_ohlcv(raw_df, cfg)
    print(f"Cleaning report: {report}")

    os.makedirs(cfg.data["processed_dir"], exist_ok=True)
    processed_path = os.path.join(cfg.data["processed_dir"], "ohlcv_cleaned.parquet")
    cleaned_df.to_parquet(processed_path, index=False)
    print(f"Saved cleaned data to {processed_path} ({len(cleaned_df)} rows)")

    dataset = build_dataset(cleaned_df, cfg)
    print(f"Train: {len(dataset['y_train'])}  Val: {len(dataset['y_val'])}  Test: {len(dataset['y_test'])}")
    print(f"Metadata: {dataset['metadata']}")


if __name__ == "__main__":
    main()
