"""Dataset profiling: missing values, duplicates, small samples, distributions."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

SMALL_SAMPLE_THRESHOLD = 30  # rule of thumb: <30 observations -> weak statistics


def load_csv(file) -> pd.DataFrame:
    """Read a CSV (path or file-like object) and normalise the index."""
    df = pd.read_csv(file)
    if df.empty or df.shape[1] == 0:
        raise ValueError("The uploaded CSV has no data.")
    return df.reset_index(drop=True)


def missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Per-column missing counts and percentages, worst first."""
    n = len(df)
    counts = df.isna().sum()
    out = pd.DataFrame(
        {
            "column": counts.index,
            "missing": counts.values.astype(int),
            "missing_pct": (counts.values / n * 100).round(2) if n else 0.0,
        }
    )
    return out.sort_values("missing", ascending=False).reset_index(drop=True)


def duplicate_info(df: pd.DataFrame) -> dict:
    """Count fully duplicated rows (every column equal to an earlier row)."""
    n = len(df)
    dups = int(df.duplicated().sum())
    return {
        "duplicate_rows": dups,
        "duplicate_pct": round(dups / n * 100, 2) if n else 0.0,
    }


def sample_size_warnings(df: pd.DataFrame, threshold: int = SMALL_SAMPLE_THRESHOLD) -> list[str]:
    """Flag a small dataset and any column with too few non-null values."""
    warnings: list[str] = []
    if len(df) < threshold:
        warnings.append(
            f"Small sample: only {len(df)} rows (< {threshold}); statistics may be unreliable."
        )
    else:
        for col in df.columns:
            valid = int(df[col].notna().sum())
            if valid < threshold:
                warnings.append(
                    f"Column '{col}' has only {valid} non-null values (< {threshold})."
                )
    return warnings


def numeric_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]


def distribution_stats(series: pd.Series) -> dict:
    """Summary statistics describing the shape of one numeric column."""
    s = pd.to_numeric(series, errors="coerce").dropna().astype(float)
    n = len(s)
    if n == 0:
        return {"n": 0}
    out = {
        "n": n,
        "mean": float(s.mean()),
        "median": float(s.median()),
        "std": float(s.std(ddof=1)) if n > 1 else 0.0,
        "min": float(s.min()),
        "q1": float(s.quantile(0.25)),
        "q3": float(s.quantile(0.75)),
        "max": float(s.max()),
        "skew": None,
        "kurtosis": None,
        "shapiro_p": None,
    }
    if n >= 3 and s.std(ddof=0) > 0:
        out["skew"] = float(stats.skew(s, bias=False))
        out["kurtosis"] = float(stats.kurtosis(s, bias=False)) if n >= 4 else None
        if n <= 5000:  # Shapiro-Wilk is unreliable / slow for very large n
            out["shapiro_p"] = float(stats.shapiro(s).pvalue)
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}


def profile_dataframe(df: pd.DataFrame) -> dict:
    """Full profile used by the UI and by the explanation layer."""
    miss = missing_values(df)
    nunique = df.nunique(dropna=True)
    num_cols = numeric_columns(df)
    return {
        "n_rows": int(len(df)),
        "n_cols": int(df.shape[1]),
        "column_types": {c: str(t) for c, t in df.dtypes.items()},
        "total_missing_cells": int(df.isna().sum().sum()),
        "missing": miss[miss["missing"] > 0].to_dict("records"),
        "duplicates": duplicate_info(df),
        "constant_columns": [c for c, k in nunique.items() if k <= 1],
        "warnings": sample_size_warnings(df),
        "numeric_columns": num_cols,
        "distributions": {c: distribution_stats(df[c]) for c in num_cols},
    }
