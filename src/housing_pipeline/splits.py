"""Train/test splitting: by time (honest) and at random (for comparison)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Split:
    name: str
    train: pd.DataFrame
    test: pd.DataFrame
    description: str


def time_split(
    frame: pd.DataFrame, test_fraction: float, *, date_column: str = "sale_date"
) -> Split:
    """Train on earlier sales, test on later ones.

    The cutoff is the date at the ``1 - test_fraction`` quantile; every sale on
    or after that day is test, so no calendar day is shared between the sides.
    """
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1")
    cutoff = frame[date_column].sort_values().iloc[int(np.floor(len(frame) * (1 - test_fraction)))]
    train = frame.loc[frame[date_column] < cutoff]
    test = frame.loc[frame[date_column] >= cutoff]
    if train.empty or test.empty:
        raise ValueError("time split produced an empty side; check the data and test_fraction")
    description = (
        f"train: sales before {cutoff:%Y-%m-%d} ({len(train):,} rows); "
        f"test: sales from {cutoff:%Y-%m-%d} on ({len(test):,} rows)"
    )
    return Split("time", train, test, description)


def random_split(frame: pd.DataFrame, test_fraction: float, *, seed: int) -> Split:
    """Shuffle rows and hold out ``test_fraction`` of them."""
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(frame))
    n_test = round(len(frame) * test_fraction)
    test = frame.iloc[np.sort(order[:n_test])]
    train = frame.iloc[np.sort(order[n_test:])]
    description = (
        f"random {1 - test_fraction:.0%}/{test_fraction:.0%} ({len(train):,} / {len(test):,} rows)"
    )
    return Split("random", train, test, description)


def make_split(kind: str, frame: pd.DataFrame, test_fraction: float, *, seed: int) -> Split:
    if kind == "time":
        return time_split(frame, test_fraction)
    if kind == "random":
        return random_split(frame, test_fraction, seed=seed)
    raise ValueError(f"Unknown split kind: {kind}")
