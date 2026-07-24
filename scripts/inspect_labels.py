"""Visual sanity check for Triple Barrier labels + class balance report.

For stratified random samples of each label class, plots price history around
the decision point t, the barrier levels, and the future window, marking where
the barrier was actually touched. Also reports label class balance and
neutral_type (timeout vs invalidated) breakdown, overall and by year.
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import load_config

LABEL_COLORS = {"bullish": "#1a7f5a", "bearish": "#c0392b", "neutral": "#6b7280"}
NEUTRAL_TYPE_COLORS = {"timeout": "#6b7280", "invalidated": "#b45309"}
N_SAMPLES_PER_CLASS = 10
CONTEXT_BARS_BEFORE = 20


def plot_sample(feat_df: pd.DataFrame, t: int, cfg, out_dir: str) -> None:
    lc = cfg.labeling
    forecast_bars = lc.forecast_bars

    start = max(0, t - CONTEXT_BARS_BEFORE)
    end = min(len(feat_df), t + forecast_bars + 3)
    window = feat_df.iloc[start:end]

    p_t = feat_df["close"].iloc[t]
    bullish_target = p_t + lc.trend_delta
    bullish_opposite = p_t - lc.opposite_delta
    bearish_target = p_t - lc.trend_delta
    bearish_opposite = p_t + lc.opposite_delta
    label_name = feat_df["label_name"].iloc[t]
    neutral_type = feat_df["neutral_type"].iloc[t]
    touch_bar = feat_df["barrier_touch_bar"].iloc[t]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(window.index, window["close"], color="#374151", linewidth=1.5, label="close")

    ax.axhline(bullish_target, color="#1a7f5a", linestyle="-", linewidth=1, label=f"bullish target ({bullish_target:.2f})")
    ax.axhline(bullish_opposite, color="#1a7f5a", linestyle="--", linewidth=1, label=f"bullish opposite ({bullish_opposite:.2f})")
    ax.axhline(bearish_target, color="#c0392b", linestyle="-", linewidth=1, label=f"bearish target ({bearish_target:.2f})")
    ax.axhline(bearish_opposite, color="#c0392b", linestyle="--", linewidth=1, label=f"bearish opposite ({bearish_opposite:.2f})")
    ax.axvline(t, color="#1f2937", linestyle=":", linewidth=1)

    future_start, future_end = t, min(t + forecast_bars, feat_df.index.max())
    ax.axvspan(future_start, future_end, color="#9ca3af", alpha=0.15, label="forecast window")

    if pd.notna(touch_bar) and touch_bar >= 1:
        touch_idx = t + int(touch_bar)
        if touch_idx in window.index:
            ax.scatter([touch_idx], [feat_df["close"].iloc[touch_idx]], color=LABEL_COLORS.get(label_name, "black"),
                       s=60, zorder=5, label="touch bar")

    title = f"t={t}  P_t={p_t:.2f}  label={label_name}  touch_bar={touch_bar}"
    if pd.notna(neutral_type):
        title += f"  neutral_type={neutral_type}"
    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=7)
    ax.set_xlabel("row index")
    ax.set_ylabel("price")
    fig.tight_layout()

    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(os.path.join(out_dir, f"sample_{label_name}_{t}.png"), dpi=120)
    plt.close(fig)


def class_balance_report(feat_df: pd.DataFrame, cfg, out_dir: str) -> dict:
    overall = feat_df["label_name"].value_counts(normalize=True).to_dict()
    print("Overall class balance:", overall)

    feat_df = feat_df.copy()
    feat_df["year"] = feat_df["timestamp"].dt.year
    by_year = feat_df.groupby("year")["label_name"].value_counts(normalize=True).unstack().fillna(0)
    print("\nClass balance by year:")
    print(by_year)

    fig, ax = plt.subplots(figsize=(8, 5))
    by_year.plot(kind="bar", stacked=True, ax=ax,
                 color=[LABEL_COLORS.get(c, "#888") for c in by_year.columns])
    ax.set_ylabel("proportion")
    ax.set_title("Label class balance by year")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "label_balance_by_year.png"), dpi=120)
    plt.close(fig)

    return {"overall": overall, "by_year": by_year.to_dict(orient="index")}


def neutral_type_report(feat_df: pd.DataFrame, cfg, out_dir: str) -> dict:
    neutral_df = feat_df[feat_df["label_name"] == "neutral"].copy()
    if len(neutral_df) == 0:
        print("\nNo neutral rows found -- skipping neutral_type report.")
        return {"overall": {}, "by_year": {}}

    overall = neutral_df["neutral_type"].value_counts(normalize=True).to_dict()
    print("\nNeutral type breakdown (share of neutral rows):", overall)

    neutral_df["year"] = neutral_df["timestamp"].dt.year
    by_year = neutral_df.groupby("year")["neutral_type"].value_counts(normalize=True).unstack().fillna(0)
    print("\nNeutral type breakdown by year:")
    print(by_year)

    fig, ax = plt.subplots(figsize=(8, 5))
    by_year.plot(kind="bar", stacked=True, ax=ax,
                 color=[NEUTRAL_TYPE_COLORS.get(c, "#888") for c in by_year.columns])
    ax.set_ylabel("proportion of neutral rows")
    ax.set_title("neutral_type breakdown by year (timeout vs invalidated)")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "neutral_type_by_year.png"), dpi=120)
    plt.close(fig)

    return {"overall": overall, "by_year": by_year.to_dict(orient="index")}


def main():
    cfg = load_config()
    feat_path = os.path.join(cfg.data["features_dir"], "features_labeled.parquet")
    feat_df = pd.read_parquet(feat_path).reset_index(drop=True)

    reports_dir = cfg.paths["reports_dir"]
    samples_dir = os.path.join(reports_dir, "label_samples")

    rng = np.random.default_rng(cfg.baselines["random_seed"])
    for label_name in ["bullish", "bearish", "neutral"]:
        candidates = feat_df.index[feat_df["label_name"] == label_name].to_numpy()
        # avoid edges where context window would be truncated too much
        candidates = candidates[(candidates > CONTEXT_BARS_BEFORE) & (candidates < len(feat_df) - cfg.labeling.forecast_bars - 3)]
        if len(candidates) == 0:
            print(f"No samples found for label {label_name}")
            continue
        chosen = rng.choice(candidates, size=min(N_SAMPLES_PER_CLASS, len(candidates)), replace=False)
        for t in chosen:
            plot_sample(feat_df, int(t), cfg, samples_dir)

    print(f"Saved label sample plots to {samples_dir}")

    label_balance = class_balance_report(feat_df, cfg, reports_dir)
    neutral_type_balance = neutral_type_report(feat_df, cfg, reports_dir)

    os.makedirs(reports_dir, exist_ok=True)
    with open(os.path.join(reports_dir, "label_balance.json"), "w") as f:
        json.dump({
            "overall": label_balance["overall"],
            "by_year": label_balance["by_year"],
            "neutral_type_overall": neutral_type_balance["overall"],
            "neutral_type_by_year": neutral_type_balance["by_year"],
        }, f, indent=2, default=str)


if __name__ == "__main__":
    main()
