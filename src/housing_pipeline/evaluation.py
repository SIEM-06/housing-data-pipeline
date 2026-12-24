"""Regression metrics in lira, bootstrap confidence intervals, residual bands."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

METRICS = ("mae", "mape", "r2")


def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def regression_metrics(y_true: Any, y_pred: Any) -> dict[str, float]:
    """MAE (TL), mean and median percentage error, R2 and signed bias.

    ``bias_pct`` is the mean of ``(pred - actual) / actual``: negative means the
    model under-prices on average.
    """
    true = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    if true.shape != pred.shape or true.size == 0:
        raise ValueError("y_true and y_pred must be non-empty and the same shape")
    error = pred - true
    return {
        "mae": float(np.mean(np.abs(error))),
        "mape": float(np.mean(np.abs(error) / true)),
        "r2": _r2(true, pred),
        "median_ape": float(np.median(np.abs(error) / true)),
        "within_20_pct": float(np.mean(np.abs(error) / true <= 0.2)),
        "bias_pct": float(np.mean(error / true)),
    }


def _resampled_sums(
    columns: list[np.ndarray], groups: Any, *, n_samples: int, seed: int
) -> np.ndarray:
    """Column totals of ``n_samples`` bootstrap samples, shape (samples, columns).

    Whole groups are drawn, not single rows: the listings of one estate office resemble
    each other, and treating them as independent would make the intervals too narrow.
    """
    codes = np.arange(len(columns[0])) if groups is None else pd.factorize(np.asarray(groups))[0]
    totals = np.column_stack([np.bincount(codes, weights=c) for c in columns])
    rng = np.random.default_rng(seed)
    drawn = rng.multinomial(len(totals), np.full(len(totals), 1 / len(totals)), size=n_samples)
    return drawn @ totals


def _bounds(values: np.ndarray, level: float) -> list[float]:
    low, high = np.quantile(values, [(1 - level) / 2, (1 + level) / 2])
    return [float(low), float(high)]


def bootstrap_ci(
    y_true: Any, y_pred: Any, groups: Any = None, *, n_samples: int, seed: int, level: float = 0.95
) -> dict[str, list[float]]:
    """Percentile bootstrap intervals for MAE, MAPE and R2."""
    true = np.asarray(y_true, dtype=float)
    error = np.asarray(y_pred, dtype=float) - true
    scaled = true - true.mean()  # keeps the squares small; R2 does not change
    columns = [np.ones_like(true), np.abs(error), np.abs(error) / true, error**2, scaled, scaled**2]
    n, mae, mape, squared, total, total_sq = _resampled_sums(
        columns, groups, n_samples=n_samples, seed=seed
    ).T
    return {
        "mae": _bounds(mae / n, level),
        "mape": _bounds(mape / n, level),
        "r2": _bounds(1 - squared / (total_sq - total**2 / n), level),
    }


def paired_mae_difference(
    y_true: Any, pred_a: Any, pred_b: Any, groups: Any = None,
    *, n_samples: int, seed: int, level: float = 0.95,
) -> dict[str, float]:  # fmt: skip
    """Bootstrap ``MAE(a) - MAE(b)`` on the same resampled rows (paired comparison)."""
    true = np.asarray(y_true, dtype=float)
    diff = np.abs(np.asarray(pred_a, dtype=float) - true) - np.abs(
        np.asarray(pred_b, dtype=float) - true
    )
    n, total = _resampled_sums([np.ones_like(true), diff], groups, n_samples=n_samples, seed=seed).T
    low, high = _bounds(total / n, level)
    return {"difference": float(diff.mean()), "ci_low": low, "ci_high": high}


PRICE_BANDS: tuple[tuple[str, float, float], ...] = (
    ("under 4M TL", 0, 4e6),
    ("4-6M TL", 4e6, 6e6),
    ("6-10M TL", 6e6, 10e6),
    ("10-20M TL", 10e6, 20e6),
    ("over 20M TL", 20e6, float("inf")),
)


def residuals_by_price_band(y_true: Any, y_pred: Any) -> pd.DataFrame:
    """Error profile per actual-price band: where is the model weak?"""
    true = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    rows = []
    for label, low, high in PRICE_BANDS:
        mask = (true >= low) & (true < high)
        if not mask.any():
            continue
        metrics = regression_metrics(true[mask], pred[mask])
        rows.append(
            {
                "price_band": label,
                "n": int(mask.sum()),
                "mae": metrics["mae"],
                "median_ape": metrics["median_ape"],
                "bias_pct": metrics["bias_pct"],
            }
        )
    return pd.DataFrame(rows)


def residuals_by_group(
    groups: pd.Series, y_true: Any, y_pred: Any, *, min_rows: int
) -> pd.DataFrame:
    """Error per district (or any other label), groups with few test rows left out."""
    table = pd.DataFrame(
        {"group": groups.to_numpy(), "true": np.asarray(y_true), "pred": np.asarray(y_pred)}
    )
    rows = []
    for name, part in table.groupby("group"):
        if len(part) >= min_rows:
            m = regression_metrics(part["true"], part["pred"])
            rows.append(
                {"group": name, "n": len(part), "mae": m["mae"], "median_ape": m["median_ape"],
                 "bias_pct": m["bias_pct"]}
            )  # fmt: skip
    out = pd.DataFrame(rows, columns=["group", "n", "mae", "median_ape", "bias_pct"])
    return out.sort_values("median_ape").reset_index(drop=True)
