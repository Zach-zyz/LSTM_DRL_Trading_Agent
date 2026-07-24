"""CLI: train + evaluate the Phase-3 LSTM model on the built dataset."""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd

from src.config import load_config
from src.dataset import build_dataset, build_sequence_dataset
from src.evaluate import print_report, save_report
from src.train import run_final_test_evaluation, run_training


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--final-test", action="store_true", help="Also run final one-time test-set evaluation")
    parser.add_argument("--epochs", type=int, default=None, help="Override cfg.lstm.max_epochs for a quick smoke run")
    args = parser.parse_args()

    cfg = load_config()
    if args.epochs is not None:
        cfg.lstm.max_epochs = args.epochs

    processed_path = os.path.join(cfg.data["processed_dir"], "ohlcv_cleaned.parquet")
    cleaned_df = pd.read_parquet(processed_path)

    dataset = build_dataset(cleaned_df, cfg)
    dataset_seq = build_sequence_dataset(dataset, cfg)
    print(f"Sequence samples -- train: {len(dataset_seq['y_train'])}  "
          f"val: {len(dataset_seq['y_val'])}  test: {len(dataset_seq['y_test'])}")

    print("=" * 60)
    print("Training LSTM")
    print("=" * 60)
    result = run_training(dataset_seq, cfg)

    print(f"\nBest checkpoint: {result['checkpoint_path']} "
          f"(val {cfg.lstm.early_stopping_metric}={result['best_val_score']:.4f})")
    if result["best_val_report"] is not None:
        save_report(result["best_val_report"], os.path.join(cfg.paths["reports_dir"], "lstm_val.json"))

    if args.final_test:
        print("\n" + "=" * 60)
        print("FINAL test-set evaluation (run once)")
        print("=" * 60)
        test_report = run_final_test_evaluation(
            result["model"], dataset_seq["X_test"], dataset_seq["y_test"],
            result["loss_fn"], result["device"], cfg.labeling.label_map, cfg.lstm.batch_size,
        )
        print_report(test_report)
        save_report(test_report, os.path.join(cfg.paths["reports_dir"], "lstm_test.json"))


if __name__ == "__main__":
    main()
