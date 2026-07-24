"""CLI: fetch historical XAUUSD 5-min data from Twelve Data and save to data/raw/."""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv

from src.config import load_config
from src.data_fetcher import TwelveDataFetcher

load_dotenv()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-date", required=True)
    parser.add_argument("--end-date", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--window-days", type=int, default=14)
    args = parser.parse_args()

    cfg = load_config()
    fetcher = TwelveDataFetcher(cfg=cfg)

    df = fetcher.fetch_history(
        symbol=cfg.symbol,
        interval=cfg.interval,
        start_date=args.start_date,
        end_date=args.end_date,
        request_max_points=cfg.data["request_max_points"],
        requests_per_day=cfg.data["requests_per_day"],
        inter_request_sleep_sec=cfg.data["inter_request_sleep_sec"],
        window_days=args.window_days,
    )

    out_path = args.out or os.path.join(
        cfg.data["raw_dir"],
        f"{cfg.symbol.replace('/', '')}_{cfg.interval}_{df['timestamp'].min().date()}_{df['timestamp'].max().date()}.csv",
    )
    fetcher.save_raw(df, out_path)


if __name__ == "__main__":
    main()
