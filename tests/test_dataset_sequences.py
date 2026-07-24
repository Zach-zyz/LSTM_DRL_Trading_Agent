import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from src.dataset import make_sequence_samples

FEATURE_COLUMNS = ["f1", "f2"]


def make_split_df(n_rows: int, marker_value: float, start_ts: str = "2020-01-01"):
    ts = pd.date_range(start_ts, periods=n_rows, freq="5min", tz="UTC")
    return pd.DataFrame({
        "timestamp": ts,
        "f1": [marker_value] * n_rows,
        "f2": [marker_value * 10] * n_rows,
        "label": list(range(n_rows)),  # distinct label per row for easy tracing
    })


def identity_scaler():
    # A scaler fit on data with mean 0/std 1 behaves as identity for our marker values,
    # but to keep the test decoupled from any specific fit data, fit a StandardScaler
    # on a wide synthetic range so transform doesn't NaN/inf on our marker values.
    scaler = StandardScaler()
    scaler.fit(np.array([[-100.0, -1000.0], [100.0, 1000.0]]))
    return scaler


def test_exact_lookback_rows_produces_one_sample():
    lookback_bars = 10
    df = make_split_df(lookback_bars, marker_value=1.0)
    scaler = identity_scaler()
    X, y, ts = make_sequence_samples(df, FEATURE_COLUMNS, scaler, lookback_bars)
    assert X.shape == (1, lookback_bars, 2)
    assert y.shape == (1,)
    assert y[0] == lookback_bars - 1  # label at the last row
    assert ts.iloc[0] == df["timestamp"].iloc[-1]


def test_one_row_short_raises():
    lookback_bars = 10
    df = make_split_df(lookback_bars - 1, marker_value=1.0)
    scaler = identity_scaler()
    with pytest.raises(ValueError):
        make_sequence_samples(df, FEATURE_COLUMNS, scaler, lookback_bars)


def test_multiple_samples_slice_correctness():
    lookback_bars = 10
    n_extra = 5
    df = make_split_df(lookback_bars + n_extra, marker_value=1.0)
    scaler = identity_scaler()
    X, y, ts = make_sequence_samples(df, FEATURE_COLUMNS, scaler, lookback_bars)

    assert X.shape == (n_extra + 1, lookback_bars, 2)

    # first sample: rows [0:lookback_bars], label at row lookback_bars-1
    expected_first = scaler.transform(df[FEATURE_COLUMNS].to_numpy())[0:lookback_bars]
    np.testing.assert_array_almost_equal(X[0], expected_first)
    assert y[0] == lookback_bars - 1

    # last sample: rows [n_extra:n_extra+lookback_bars], label at the last row
    expected_last = scaler.transform(df[FEATURE_COLUMNS].to_numpy())[n_extra:n_extra + lookback_bars]
    np.testing.assert_array_almost_equal(X[-1], expected_last)
    assert y[-1] == lookback_bars + n_extra - 1


def test_cross_split_isolation():
    """Each split's windows must only ever contain that split's own marker value."""
    lookback_bars = 5
    scaler = identity_scaler()

    df_a = make_split_df(lookback_bars + 3, marker_value=1.0)
    df_b = make_split_df(lookback_bars + 3, marker_value=2.0)
    df_c = make_split_df(lookback_bars + 3, marker_value=3.0)

    X_a, _, _ = make_sequence_samples(df_a, FEATURE_COLUMNS, scaler, lookback_bars)
    X_b, _, _ = make_sequence_samples(df_b, FEATURE_COLUMNS, scaler, lookback_bars)
    X_c, _, _ = make_sequence_samples(df_c, FEATURE_COLUMNS, scaler, lookback_bars)

    expected_a = scaler.transform([[1.0, 10.0]])[0, 0]
    expected_b = scaler.transform([[2.0, 20.0]])[0, 0]
    expected_c = scaler.transform([[3.0, 30.0]])[0, 0]

    assert np.allclose(X_a[:, :, 0], expected_a)
    assert np.allclose(X_b[:, :, 0], expected_b)
    assert np.allclose(X_c[:, :, 0], expected_c)

    # no overlap between the three splits' scaled marker values
    assert not np.isclose(expected_a, expected_b)
    assert not np.isclose(expected_b, expected_c)
    assert not np.isclose(expected_a, expected_c)


def test_timestamps_align_with_y():
    lookback_bars = 5
    df = make_split_df(lookback_bars + 3, marker_value=1.0)
    scaler = identity_scaler()
    X, y, ts = make_sequence_samples(df, FEATURE_COLUMNS, scaler, lookback_bars)

    assert len(ts) == len(y) == len(X)
    # timestamps must be the timestamp of the LAST bar in each window, i.e. same row as label
    for i in range(len(y)):
        label_row = y[i]
        assert ts.iloc[i] == df["timestamp"].iloc[label_row]
