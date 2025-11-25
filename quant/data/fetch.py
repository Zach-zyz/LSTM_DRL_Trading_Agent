from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Iterable, Sequence

import pandas as pd
from finrl.meta.preprocessor.yahoodownloader import YahooDownloader


def download_data(
    tickers: Sequence[str],
    start_date: str,
    end_date: str | None = None,
) -> pd.DataFrame:
    """
    Download OHLCV data via FinRL YahooDownloader.
    """
    end = end_date or datetime.today().strftime("%Y-%m-%d")
    return YahooDownloader(
        start_date=start_date,
        end_date=end,
        ticker_list=list(tickers),
    ).fetch_data()


def download_from_config(finrl_cfg) -> pd.DataFrame:
    """
    Convenience wrapper using Config().finrl.
    """
    end = finrl_cfg.end_date or datetime.today().strftime("%Y-%m-%d")
    return download_data(
        tickers=finrl_cfg.tickers,
        start_date=finrl_cfg.start_date,
        end_date=end,
    )


