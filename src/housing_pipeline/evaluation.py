"""Regression metrics in dollars, bootstrap confidence intervals, residual bands."""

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
    """MAE (USD), MAPE (fraction), R2, median absolute error and signed bias.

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
        "median_ae": float(np.median(np.abs(error))),
        "bias_pct": float(np.mean(error / true)),
    }


def bootstrap_ci(
    y_true: Any, y_pred: Any, *, n_samples: int, seed: int, level: float = 0.95
) -> dict[str, tuple[float, float]]:
    """Percentile bootstrap CIs for MAE, MAPE and R2 (resampling test rows)."""
    true = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(true), size=(n_samples, len(true)))
    t, p = true[idx], pred[idx]
    abs_err = np.abs(p - t)
    mae = abs_err.mean(axis=1)
    mape = (abs_err / t).mean(axis=1)
    ss_res = ((t - p) ** 2).sum(axis=1)
    ss_tot = ((t - t.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
    r2 = 1.0 - ss_res / ss_tot
    lo, hi = (1 - level) / 2 * 100, (1 + level) / 2 * 100
    return {
        name: (float(np.percentile(values, lo)), float(np.percentile(values, hi)))
        for name, values in (("mae", mae), ("mape", mape), ("r2", r2))
    }


def paired_mae_difference(
    y_true: Any, pred_a: Any, pred_b: Any, *, n_samples: int, seed: int, level: float = 0.95
) -> dict[str, float]:
    """Bootstrap ``MAE(a) - MAE(b)`` on the same resampled rows (paired comparison)."""
    true = np.asarray(y_true, dtype=float)
    diff = np.abs(np.asarray(pred_a, dtype=float) - true) - np.abs(
        np.asarray(pred_b, dtype=float) - true
    )
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(true), size=(n_samples, len(true)))
    samples = diff[idx].mean(axis=1)
    lo, hi = (1 - level) / 2 * 100, (1 + level) / 2 * 100
    return {
        "difference": float(diff.mean()),
        "ci_low": float(np.percentile(samples, lo)),
        "ci_high": float(np.percentile(samples, hi)),
    }


PRICE_BANDS: tuple[tuple[str, float, float], ...] = (
    ("under $300k", 0, 300_000),
    ("$300k-$450k", 300_000, 450_000),
    ("$450k-$650k", 450_000, 650_000),
    ("$650k-$1M", 650_000, 1_000_000),
    ("over $1M", 1_000_000, float("inf")),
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
                "mape": metrics["mape"],
                "bias_pct": metrics["bias_pct"],
            }
        )
    return pd.DataFrame(rows)
