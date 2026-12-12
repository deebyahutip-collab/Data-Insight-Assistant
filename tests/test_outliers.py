import numpy as np
import pandas as pd

from src import outliers


def _series_with_outlier():
    rng = np.random.default_rng(1)
    vals = list(rng.normal(50, 2, 60)) + [500.0]
    return pd.Series(vals)


def test_detects_obvious_outlier():
    s = _series_with_outlier()
    mask = outliers.zscore_outliers(s, 3.0)
    assert mask.sum() == 1 and mask.iloc[-1]


def test_threshold_changes_result():
    s = _series_with_outlier()
    assert outliers.zscore_outliers(s, 10.0).sum() == 0


def test_constant_column_has_no_outliers():
    assert outliers.zscore_outliers(pd.Series([7.0] * 20)).sum() == 0


def test_nan_is_ignored_and_not_flagged():
    s = _series_with_outlier()
    s.iloc[3] = np.nan
    mask = outliers.zscore_outliers(s)
    assert not mask.iloc[3]
    assert mask.iloc[-1]


def test_tiny_sample_cannot_flag():
    s = pd.Series([1.0, 2.0, 3.0, 1000.0])
    assert outliers.max_possible_z(4) < 3.0
    assert outliers.zscore_outliers(s, 3.0).sum() == 0


def test_summary_and_rows():
    df = pd.DataFrame({"v": _series_with_outlier(), "label": ["a"] * 61})
    summ = outliers.outlier_summary(df, 3.0)
    assert list(summ["column"]) == ["v"] and summ.iloc[0]["outliers"] == 1
    rows = outliers.outlier_rows(df, "v", 3.0)
    assert len(rows) == 1 and rows.iloc[0]["z_score"] > 3
