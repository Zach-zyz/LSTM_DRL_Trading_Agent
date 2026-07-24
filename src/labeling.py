"""Triple Barrier labeling for 3-class direction prediction.

For each bar t, evaluates two independent symmetric scenarios over the future
window t+1..t+forecast_bars:
  - bullish: does price reach P_t + trend_delta before P_t - opposite_delta?
  - bearish: does price reach P_t - trend_delta before P_t + opposite_delta?

Both scenarios use the SAME trend_delta/opposite_delta magnitudes, so the
reward:risk ratio is identical in both directions (the earlier asymmetric
up_target_price_delta/down_stop_price_delta design gave bullish a
trend_delta:opposite_delta ratio but bearish the inverted opposite_delta:trend_delta
ratio -- this replaces that with consistent symmetric barriers).

neutral splits into two sub-types (recorded in `neutral_type`, not part of the
3-class training label):
  - "timeout": neither direction's target was ever touched in the window.
  - "invalidated": some direction's target WAS eventually touched, but that
    direction's own opposite/stop line was touched first (or same-bar tie).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

BEARISH = 0
NEUTRAL = 1
BULLISH = 2

NEUTRAL_TIMEOUT = "timeout"
NEUTRAL_INVALIDATED = "invalidated"


def compute_triple_barrier_labels(
    df: pd.DataFrame,
    forecast_bars: int,
    trend_delta: float,
    opposite_delta: float,
    boundary_operator: str = "gte",
    same_bar_ambiguity_rule: str = "neutral",
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Returns (label, barrier_touch_bar, neutral_type), index-aligned with df.

    label is NaN for rows where t+forecast_bars exceeds available data.
    barrier_touch_bar is the k in 1..forecast_bars that resolved the label
    (for bullish/bearish: when the winning target was touched; for
    neutral/invalidated: when the invalidating opposite was touched; for
    neutral/timeout: -1), or NaN alongside NaN label.
    neutral_type is "timeout"/"invalidated" for neutral rows, None otherwise.
    """
    if same_bar_ambiguity_rule != "neutral":
        raise NotImplementedError("only same_bar_ambiguity_rule='neutral' is implemented")
    if boundary_operator not in ("gte", "gt"):
        raise ValueError("boundary_operator must be 'gte' or 'gt'")

    close = df["close"].to_numpy()
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    n = len(df)

    labels = np.full(n, np.nan)
    touch_bar = np.full(n, np.nan)
    neutral_type = np.full(n, None, dtype=object)

    for t in range(n):
        if t + forecast_bars >= n:
            continue  # insufficient future data

        p_t = close[t]
        bullish_target = p_t + trend_delta
        bullish_opposite = p_t - opposite_delta
        bearish_target = p_t - trend_delta
        bearish_opposite = p_t + opposite_delta

        bt_bar = bo_bar = st_bar = so_bar = None

        for k in range(1, forecast_bars + 1):
            idx = t + k
            h, l = high[idx], low[idx]

            if boundary_operator == "gte":
                hits_bullish_target = h >= bullish_target
                hits_bullish_opposite = l <= bullish_opposite
                hits_bearish_target = l <= bearish_target
                hits_bearish_opposite = h >= bearish_opposite
            else:
                hits_bullish_target = h > bullish_target
                hits_bullish_opposite = l < bullish_opposite
                hits_bearish_target = l < bearish_target
                hits_bearish_opposite = h > bearish_opposite

            if bt_bar is None and hits_bullish_target:
                bt_bar = k
            if bo_bar is None and hits_bullish_opposite:
                bo_bar = k
            if st_bar is None and hits_bearish_target:
                st_bar = k
            if so_bar is None and hits_bearish_opposite:
                so_bar = k

            if bt_bar is not None and bo_bar is not None and st_bar is not None and so_bar is not None:
                break  # all four levels resolved, no need to scan further

        bullish_invalidated = bo_bar is not None and (bt_bar is None or bo_bar <= bt_bar)
        bullish_valid = bt_bar is not None and not bullish_invalidated

        bearish_invalidated = so_bar is not None and (st_bar is None or so_bar <= st_bar)
        bearish_valid = st_bar is not None and not bearish_invalidated

        if bullish_valid and bearish_valid:
            # Only reachable when opposite_delta >= trend_delta. Earlier target wins;
            # same-bar tie -> conservative neutral/invalidated.
            if bt_bar < st_bar:
                labels[t], touch_bar[t] = BULLISH, bt_bar
            elif st_bar < bt_bar:
                labels[t], touch_bar[t] = BEARISH, st_bar
            else:
                labels[t] = NEUTRAL
                neutral_type[t] = NEUTRAL_INVALIDATED
                touch_bar[t] = bt_bar
        elif bullish_valid:
            labels[t], touch_bar[t] = BULLISH, bt_bar
        elif bearish_valid:
            labels[t], touch_bar[t] = BEARISH, st_bar
        elif bt_bar is not None or st_bar is not None:
            # some target was eventually touched, but invalidated by its own opposite
            labels[t] = NEUTRAL
            neutral_type[t] = NEUTRAL_INVALIDATED
            invalidation_bars = [b for b in (bo_bar, so_bar) if b is not None]
            touch_bar[t] = min(invalidation_bars)
        else:
            # neither target ever touched within the window
            labels[t] = NEUTRAL
            neutral_type[t] = NEUTRAL_TIMEOUT
            touch_bar[t] = -1

    label_series = pd.Series(labels, index=df.index, name="label")
    touch_series = pd.Series(touch_bar, index=df.index, name="barrier_touch_bar")
    neutral_type_series = pd.Series(neutral_type, index=df.index, name="neutral_type")
    return label_series, touch_series, neutral_type_series


def add_labels(df: pd.DataFrame, cfg) -> pd.DataFrame:
    """Adds `label` (Int64, nullable), `label_name`, `barrier_touch_bar`,
    `neutral_type` columns."""
    lc = cfg.labeling
    label, touch_bar, neutral_type = compute_triple_barrier_labels(
        df,
        forecast_bars=lc.forecast_bars,
        trend_delta=lc.trend_delta,
        opposite_delta=lc.opposite_delta,
        boundary_operator=lc.boundary_operator,
        same_bar_ambiguity_rule=lc.same_bar_ambiguity_rule,
    )

    out = df.copy()
    out["label"] = label.astype("Int64")
    out["barrier_touch_bar"] = touch_bar.astype("Int64")
    out["neutral_type"] = neutral_type

    inv_label_map = {v: k for k, v in lc.label_map.items()}
    out["label_name"] = out["label"].map(inv_label_map)

    return out
