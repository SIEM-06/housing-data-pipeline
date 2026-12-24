"""Price ranges with a measured hit rate: conformalised quantile regression.

Two quantile models learn how wide the range should be for each kind of flat. The listings
of estate offices they have not seen then show how far off those ranges are, and one
correction is added on both sides so that the target share of them falls inside
(Romano, Patterson and Candes, 2019, https://arxiv.org/abs/1905.03222). Everything
happens on the log of actual price / estimated price, so a range scales with the flat.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GroupShuffleSplit


def _quantile_model(quantile: float, columns: list[str], seed: int, n_threads: int) -> Any:
    from sklearn.pipeline import make_pipeline

    return make_pipeline(
        ColumnTransformer([("num", "passthrough", columns)]),
        LGBMRegressor(
            objective="quantile", alpha=quantile, n_estimators=200, learning_rate=0.04,
            num_leaves=15, min_child_samples=60, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, random_state=seed, n_jobs=n_threads, verbose=-1,
            deterministic=True, force_row_wise=True,
        ),
    )  # fmt: skip


@dataclass
class PriceInterval:
    """Lower and upper bound around a price estimate."""

    low_model: Any
    high_model: Any
    correction: float
    level: float

    @classmethod
    def fit(
        cls,
        X: pd.DataFrame,
        log_ratio: np.ndarray,
        groups: pd.Series,
        *,
        level: float,
        seed: int,
        n_threads: int,
        calibration_fraction: float = 0.4,
    ) -> PriceInterval:
        """``log_ratio`` = log(actual / out-of-sample estimate); ``groups`` stay together."""
        splitter = GroupShuffleSplit(1, test_size=calibration_fraction, random_state=seed)
        learn, check = next(splitter.split(X, groups=groups))
        columns = list(X.columns)
        tail = (1 - level) / 2
        models = [
            _quantile_model(q, columns, seed, n_threads).fit(X.iloc[learn], log_ratio[learn])
            for q in (tail, 1 - tail)
        ]
        unseen, actual = X.iloc[check], log_ratio[check]
        miss = np.maximum(models[0].predict(unseen) - actual, actual - models[1].predict(unseen))
        rank = min(1.0, np.ceil((len(miss) + 1) * level) / len(miss))
        return cls(models[0], models[1], float(np.quantile(miss, rank, method="higher")), level)

    def predict(self, X: pd.DataFrame, estimate: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Bounds in lira; the estimate always lies inside its own range."""
        low = np.minimum(self.low_model.predict(X) - self.correction, 0)
        high = np.maximum(self.high_model.predict(X) + self.correction, 0)
        return estimate * np.exp(low), estimate * np.exp(high)
