"""Z-score outlier detection (SciPy)."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

from .profiler import numeric_columns

DEFAULT_THRESHOLD = 3.0


def zscores(series: pd.Series) -> pd.Series:
    """Population z-scores; NaN stays NaN; constant/too-short columns give all-NaN."""
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    z = np.full(len(values), np.nan)
    valid = ~np.isnan(values)
    if valid.sum() >= 3 and np.std(values[valid]) > 0:
        z[valid] = stats.zscore(values[valid], ddof=0)
    return pd.Series(z, index=series.index, name=series.name)


def zscore_outliers(series: pd.Series, threshold: float = DEFAULT_THRESHOLD) -> pd.Series:
    """Boolean mask: |z| > threshold."""
    return (zscores(series).abs() > threshold).fillna(False)


def max_possible_z(n: int) -> float:
    """With n points the largest attainable |z| is (n-1)/sqrt(n)."""
    return (n - 1) / math.sqrt(n) if n > 0 else 0.0


def outlier_summary(df: pd.DataFrame, threshold: float = DEFAULT_THRESHOLD) -> pd.DataFrame:
    rows = []
    for col in numeric_columns(df):
        z = zscores(df[col])
        n_valid = int(z.notna().sum())
        n_out = int((z.abs() > threshold).sum())
        rows.append(
            {
                "column": col,
                "n_valid": n_valid,
                "outliers": n_out,
                "outlier_pct": round(n_out / n_valid * 100, 2) if n_valid else 0.0,
                "max_abs_z": round(float(z.abs().max()), 3) if n_valid else None,
                "can_flag": max_possible_z(n_valid) > threshold,
            }
        )
    cols = ["column", "n_valid", "outliers", "outlier_pct", "max_abs_z", "can_flag"]
    return pd.DataFrame(rows, columns=cols)


def outlier_rows(df: pd.DataFrame, column: str, threshold: float = DEFAULT_THRESHOLD) -> pd.DataFrame:
    """Rows flagged for one column, with their z-score attached."""
    z = zscores(df[column])
    flagged = df.loc[z.abs() > threshold].copy()
    flagged["z_score"] = z.loc[flagged.index].round(3)
    return flagged.sort_values("z_score", key=lambda s: s.abs(), ascending=False)
