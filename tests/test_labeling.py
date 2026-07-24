import numpy as np
import pandas as pd
import pytest

from src.labeling import BEARISH, BULLISH, NEUTRAL, NEUTRAL_INVALIDATED, NEUTRAL_TIMEOUT, compute_triple_barrier_labels


def make_df(closes, highs, lows):
    return pd.DataFrame({"close": closes, "high": highs, "low": lows})


def test_bullish_clean():
    # P_t=100, trend_delta=2, opposite_delta=1 -> bullish_target=102, bullish_opposite=99
    # bar1 touches bullish_target only
    closes = [100] * 7
    highs = [100, 103, 100, 100, 100, 100, 100]
    lows = [100, 100, 100, 100, 100, 100, 100]
    df = make_df(closes, highs, lows)
    label, touch, ntype = compute_triple_barrier_labels(df, forecast_bars=6, trend_delta=2.0, opposite_delta=1.0)
    assert label[0] == BULLISH
    assert touch[0] == 1
    assert ntype[0] is None


def test_bearish_clean():
    # bearish_target=98, bearish_opposite=101 -- bar1 touches bearish_target only
    closes = [100] * 7
    highs = [100, 100, 100, 100, 100, 100, 100]
    lows = [100, 97, 100, 100, 100, 100, 100]
    df = make_df(closes, highs, lows)
    label, touch, ntype = compute_triple_barrier_labels(df, forecast_bars=6, trend_delta=2.0, opposite_delta=1.0)
    assert label[0] == BEARISH
    assert touch[0] == 1
    assert ntype[0] is None


def test_bullish_invalidated():
    # bullish_opposite(99) touched at bar1 before bullish_target(102) touched at bar2
    # bearish_target(98) never touched (low stays at 98.5, above 98) so bearish never competes
    closes = [100] * 7
    highs = [100, 100.5, 103, 100, 100, 100, 100]
    lows = [100, 98.5, 100, 100, 100, 100, 100]
    df = make_df(closes, highs, lows)
    label, touch, ntype = compute_triple_barrier_labels(df, forecast_bars=6, trend_delta=2.0, opposite_delta=1.0)
    assert label[0] == NEUTRAL
    assert ntype[0] == NEUTRAL_INVALIDATED
    assert touch[0] == 1  # the bar where bullish_opposite was touched, invalidating it


def test_bearish_invalidated():
    # bearish_opposite(101) touched at bar1 before bearish_target(98) touched at bar2
    closes = [100] * 7
    highs = [100, 101, 100, 100, 100, 100, 100]
    lows = [100, 99.5, 98, 100, 100, 100, 100]
    df = make_df(closes, highs, lows)
    label, touch, ntype = compute_triple_barrier_labels(df, forecast_bars=6, trend_delta=2.0, opposite_delta=1.0)
    assert label[0] == NEUTRAL
    assert ntype[0] == NEUTRAL_INVALIDATED
    assert touch[0] == 1


def test_neutral_timeout():
    # neither target (102 / 98) ever touched across the whole window
    closes = [100] * 7
    highs = [100, 100.5, 100.5, 100.5, 100.5, 100.5, 100.5]
    lows = [100, 99.5, 99.5, 99.5, 99.5, 99.5, 99.5]
    df = make_df(closes, highs, lows)
    label, touch, ntype = compute_triple_barrier_labels(df, forecast_bars=6, trend_delta=2.0, opposite_delta=1.0)
    assert label[0] == NEUTRAL
    assert ntype[0] == NEUTRAL_TIMEOUT
    assert touch[0] == -1


def test_same_bar_target_and_own_opposite():
    # bar1 touches bullish_target(102, via high=103) AND bullish_opposite(99, via low=98.5) in the same bar
    # low=98.5 does not reach bearish_target(98), so bearish never competes
    closes = [100] * 7
    highs = [100, 103, 100, 100, 100, 100, 100]
    lows = [100, 98.5, 100, 100, 100, 100, 100]
    df = make_df(closes, highs, lows)
    label, touch, ntype = compute_triple_barrier_labels(df, forecast_bars=6, trend_delta=2.0, opposite_delta=1.0)
    assert label[0] == NEUTRAL
    assert ntype[0] == NEUTRAL_INVALIDATED
    assert touch[0] == 1


def test_double_valid_earlier_target_wins():
    # trend_delta=1.0, opposite_delta=2.0 (opposite > trend -- only reachable in this
    # theoretical configuration, not allowed by config validation but the labeling
    # function itself doesn't enforce that constraint)
    # bullish_target=101, bullish_opposite=98; bearish_target=99, bearish_opposite=102
    # bar1: touches bullish_target(101) only. bar2: touches bearish_target(99) only.
    closes = [100] * 7
    highs = [100, 101.5, 100, 100, 100, 100, 100]
    lows = [100, 99.5, 98.5, 100, 100, 100, 100]
    df = make_df(closes, highs, lows)
    label, touch, ntype = compute_triple_barrier_labels(df, forecast_bars=6, trend_delta=1.0, opposite_delta=2.0)
    assert label[0] == BULLISH  # bt_bar=1 < st_bar=2
    assert touch[0] == 1
    assert ntype[0] is None


def test_double_valid_same_bar_tie():
    # same setup, but both targets touched in the exact same bar -> ambiguous -> neutral
    closes = [100] * 7
    highs = [100, 101, 100, 100, 100, 100, 100]
    lows = [100, 99, 100, 100, 100, 100, 100]
    df = make_df(closes, highs, lows)
    label, touch, ntype = compute_triple_barrier_labels(df, forecast_bars=6, trend_delta=1.0, opposite_delta=2.0)
    assert label[0] == NEUTRAL
    assert ntype[0] == NEUTRAL_INVALIDATED
    assert touch[0] == 1


def test_insufficient_future_data():
    closes = [100] * 4
    highs = [100] * 4
    lows = [100] * 4
    df = make_df(closes, highs, lows)
    label, touch, ntype = compute_triple_barrier_labels(df, forecast_bars=6, trend_delta=2.0, opposite_delta=1.0)
    assert np.isnan(label[0])
    assert np.isnan(touch[0])
    assert ntype[0] is None


def test_boundary_operator_gte_vs_gt():
    # high exactly equals bullish_target (102)
    closes = [100] * 7
    highs = [100, 102, 100, 100, 100, 100, 100]
    lows = [100, 100, 100, 100, 100, 100, 100]
    df = make_df(closes, highs, lows)

    label_gte, touch_gte, _ = compute_triple_barrier_labels(
        df, forecast_bars=6, trend_delta=2.0, opposite_delta=1.0, boundary_operator="gte")
    assert label_gte[0] == BULLISH
    assert touch_gte[0] == 1

    label_gt, touch_gt, ntype_gt = compute_triple_barrier_labels(
        df, forecast_bars=6, trend_delta=2.0, opposite_delta=1.0, boundary_operator="gt")
    assert label_gt[0] == NEUTRAL
    assert ntype_gt[0] == NEUTRAL_TIMEOUT
    assert touch_gt[0] == -1


def test_invalid_same_bar_rule_raises():
    df = make_df([100] * 7, [100] * 7, [100] * 7)
    with pytest.raises(NotImplementedError):
        compute_triple_barrier_labels(df, forecast_bars=6, trend_delta=2.0, opposite_delta=1.0,
                                       same_bar_ambiguity_rule="stop_first")


def test_invalid_boundary_operator_raises():
    df = make_df([100] * 7, [100] * 7, [100] * 7)
    with pytest.raises(ValueError):
        compute_triple_barrier_labels(df, forecast_bars=6, trend_delta=2.0, opposite_delta=1.0,
                                       boundary_operator="invalid")


def test_regression_asymmetric_bug_fixed():
    """The OLD implementation used a single asymmetric pair of levels
    (upper=P_t+up_target_price_delta, lower=P_t-down_stop_price_delta) for BOTH
    directions, so a bar touching 'lower' was immediately labeled BEARISH even
    though 'lower' (P_t-1.0) was only 1.0 away -- a much smaller move than the
    2.0 a genuine bearish signal should require (to match the 2:1 reward:risk
    ratio bullish gets). This exact data would have been labeled BEARISH under
    the old code; the new symmetric algorithm correctly does not, since
    bearish_target (P_t-trend_delta=98) is never touched -- only
    bullish_opposite (P_t-opposite_delta=99) is, which does nothing on its own
    since bullish_target was never reached either."""
    closes = [100] * 7
    highs = [100, 100, 100, 100, 100, 100, 100]
    lows = [100, 99, 100, 100, 100, 100, 100]
    df = make_df(closes, highs, lows)
    label, touch, ntype = compute_triple_barrier_labels(df, forecast_bars=6, trend_delta=2.0, opposite_delta=1.0)
    assert label[0] == NEUTRAL  # NOT bearish, unlike the old asymmetric implementation
    assert ntype[0] == NEUTRAL_TIMEOUT
