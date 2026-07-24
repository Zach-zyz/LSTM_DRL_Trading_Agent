"""CLI: train + evaluate Phase-2 baseline models on the built dataset."""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd

from src.baselines import run_all_baselines
from src.config import load_config
from src.dataset import build_dataset
from src.evaluate import print_report, report_to_dict, save_report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--final-test", action="store_true", help="Also run final one-time test-set evaluation")
    args = parser.parse_args()

    cfg = load_config()
    processed_path = os.path.join(cfg.data["processed_dir"], "ohlcv_cleaned.parquet")
    cleaned_df = pd.read_parquet(processed_path)

    dataset = build_dataset(cleaned_df, cfg)

    print("=" * 60)
    print("Validation-set baseline comparison")
    print("=" * 60)
    val_results = run_all_baselines(dataset, cfg, eval_split="val")
    for name, report in val_results.items():
        print(f"\n--- {name} ---")
        print_report(report)
        save_report(report, os.path.join(cfg.paths["reports_dir"], f"baseline_val_{name}.json"))

    if args.final_test:
        print("\n" + "=" * 60)
        print("FINAL test-set evaluation (run once)")
        print("=" * 60)
        test_results = run_all_baselines(dataset, cfg, eval_split="test")
        for name, report in test_results.items():
            print(f"\n--- {name} ---")
            print_report(report)
            save_report(report, os.path.join(cfg.paths["reports_dir"], f"baseline_test_{name}.json"))


if __name__ == "__main__":
    main()
