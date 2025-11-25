#!/usr/bin/env python
import argparse
from quant.config import get_config
from quant.data.fetch import download_data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config")
    parser.add_argument("--start_date", default=None)
    parser.add_argument("--end_date", default=None)
    parser.add_argument("--tickers", nargs="+", default=None)
    args = parser.parse_args()
    cfg = get_config(args.config)

    start_date = args.start_date or cfg.finrl.start_date
    end_date = args.end_date or cfg.finrl.end_date
    tickers = args.tickers or list(cfg.finrl.tickers)

    data_raw = download_data(
        tickers=tickers,
        start_date=start_date,
        end_date=end_date,
    )
    print(data_raw.head())


if __name__ == "__main__":
    main()

