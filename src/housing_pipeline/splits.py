"""Train/test splitting: three questions, from easy to hard.

* ``random``        - how good is the model on a flat whose twins it has seen?
* ``office``        - how good is it on listings of estate offices it has never met?
* ``neighbourhood`` - how good is it in a neighbourhood it has never seen?

The office split is the headline. An estate office posts several flats of one building
with near-identical descriptions and prices, so a random split leaks the answer.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

SPLIT_KINDS = ("office", "random", "neighbourhood")


@dataclass(frozen=True)
class Split:
    name: str
    train: pd.DataFrame
    test: pd.DataFrame
    description: str


def _groups(kind: str, frame: pd.DataFrame) -> pd.Series:
    if kind == "office":
        return frame["seller"]
    return frame["district"] + " / " + frame["neighborhood"]


def make_split(kind: str, frame: pd.DataFrame, test_fraction: float, *, seed: int) -> Split:
    """Hold out ``test_fraction`` of the rows, offices or neighbourhoods."""
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1")
    if kind == "random":
        order = np.random.default_rng(seed).permutation(len(frame))
        cut = round(len(frame) * test_fraction)
        test, train = np.sort(order[:cut]), np.sort(order[cut:])
        what = f"{len(train):,} / {len(test):,} listings at random"
    elif kind in SPLIT_KINDS:
        groups = _groups(kind, frame)
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_fraction, random_state=seed)
        train, test = next(splitter.split(frame, groups=groups))
        unit = "estate offices" if kind == "office" else "neighbourhoods"
        what = (
            f"{groups.iloc[train].nunique():,} / {groups.iloc[test].nunique():,} {unit} "
            f"({len(train):,} / {len(test):,} listings), none on both sides"
        )
    else:
        raise ValueError(f"Unknown split kind: {kind}")
    return Split(kind, frame.iloc[train], frame.iloc[test], what)


def office_folds(frame: pd.DataFrame, folds: int) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Cross-validation folds in which every office is on one side only."""
    yield from GroupKFold(n_splits=folds).split(frame, groups=frame["seller"])
