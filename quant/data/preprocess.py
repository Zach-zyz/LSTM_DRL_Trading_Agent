from __future__ import annotations

import numpy as np
import pandas as pd
from finrl.meta.preprocessor.preprocessors import FeatureEngineer, data_split


def feature_engineer(
    data_raw: pd.DataFrame,
    indicators: list[str],
    use_turbulence: bool = False,
    use_vix: bool = False,
) -> pd.DataFrame:
    """
    Apply FinRL FeatureEngineer consistent with the notebook.
    """
    fe = FeatureEngineer(
        use_technical_indicator=True,
        tech_indicator_list=indicators,
        use_turbulence=use_turbulence,
        use_vix=use_vix,
        user_defined_feature=False,
    )
    data_fe = fe.preprocess_data(data_raw)
    data_fe = data_fe.fillna(0).replace(np.inf, 0)
    return data_fe


def split_train_test(
    data_fe: pd.DataFrame,
    start_date: str,
    split_date: str,
    end_date: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split into train/test using FinRL data_split helper.
    """
    train_df = data_split(data_fe, start_date, split_date)
    test_df = data_split(data_fe, split_date, end_date)
    return train_df, test_df


