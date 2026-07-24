import numpy as np
import pytest

from src.config import load_config
from src.dataset import compute_split_indices


@pytest.fixture
def split_cfg():
    return load_config().split


def test_no_overlap_and_within_bounds(split_cfg):
    n_rows = 10_000
    embargo = 150
    idx = compute_split_indices(n_rows, split_cfg, embargo)

    all_idx = np.concatenate([idx.train_idx, idx.val_idx, idx.test_idx])
    assert len(all_idx) == len(set(all_idx.tolist())), "indices must not overlap across splits"
    assert all_idx.min() >= 0
    assert all_idx.max() < n_rows


def test_embargo_gap_respected(split_cfg):
    n_rows = 10_000
    embargo = 150
    idx = compute_split_indices(n_rows, split_cfg, embargo)

    assert idx.val_idx.min() - idx.train_idx.max() >= embargo
    assert idx.test_idx.min() - idx.val_idx.max() >= embargo


def test_ratios_approximately_respected(split_cfg):
    n_rows = 100_000
    embargo = 150
    idx = compute_split_indices(n_rows, split_cfg, embargo)

    assert abs(len(idx.train_idx) / n_rows - split_cfg.train_ratio) < 0.01
    assert abs(len(idx.val_idx) / n_rows - split_cfg.val_ratio) < 0.01


def test_raises_when_too_small(split_cfg):
    with pytest.raises(ValueError):
        compute_split_indices(n_rows=100, split_cfg=split_cfg, embargo_bars=150)
