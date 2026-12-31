from dataclasses import dataclass
from typing import Sequence
import numpy as np


@dataclass(frozen=True)
class KolektorSDD2Stats:
    total_images: int = 3335
    total_pos: int = 356
    total_neg: int = 2979
    train_total: int = 2331
    train_neg: int = 2085
    train_pos: int = 246
    test_total: int = 1004
    test_neg: int = 894
    test_pos: int = 110


def split_nominal_three_way(
    items: Sequence,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    cal_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list, list, list]:
    if not np.isclose(train_ratio + val_ratio + cal_ratio, 1.0):
        raise ValueError("train_ratio + val_ratio + cal_ratio must sum to 1.0")

    n = len(items)
    if n < 3:
        raise ValueError(f"Need at least 3 nominal samples for 3-way split, got {n}")

    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)

    n_train = max(1, int(round(n * train_ratio)))
    n_val = max(1, int(round(n * val_ratio)))
    if n_train + n_val >= n:
        n_train = max(1, n - 2)
        n_val = 1

    train_items = [items[i] for i in idx[:n_train]]
    val_items = [items[i] for i in idx[n_train : n_train + n_val]]
    cal_items = [items[i] for i in idx[n_train + n_val :]]
    return train_items, val_items, cal_items
