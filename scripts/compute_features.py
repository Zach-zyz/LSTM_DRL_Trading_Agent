#!/usr/bin/env python
from quant.config import get_config
from quant.data.fetch import download_from_config
from quant.data.preprocess import feature_engineer


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args()
    cfg = get_config(args.config)
    data_raw = download_from_config(cfg.finrl)
    data_fe = feature_engineer(data_raw, indicators=list(cfg.finrl.indicators))

    print(data_fe.head())
    print(data_fe.columns.tolist())


if __name__ == "__main__":
    main()

