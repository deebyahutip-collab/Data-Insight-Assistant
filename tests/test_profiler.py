import numpy as np
import pandas as pd
import pytest

from src import profiler


def test_missing_values_counts_and_order():
    df = pd.DataFrame({"a": [1, None, None, 4], "b": [1, 2, 3, None], "c": [1, 2, 3, 4]})
    m = profiler.missing_values(df)
    assert m.iloc[0]["column"] == "a" and m.iloc[0]["missing"] == 2
    assert m.iloc[0]["missing_pct"] == 50.0
    assert m.set_index("column").loc["c", "missing"] == 0


def test_duplicates():
    df = pd.DataFrame({"a": [1, 1, 2], "b": ["x", "x", "y"]})
    info = profiler.duplicate_info(df)
    assert info["duplicate_rows"] == 1
    assert info["duplicate_pct"] == pytest.approx(33.33, abs=0.01)


def test_small_sample_warning():
    df = pd.DataFrame({"a": range(10)})
    assert any("Small sample" in w for w in profiler.sample_size_warnings(df))


def test_sparse_column_warning():
    vals = [1.0] * 5 + [np.nan] * 45
    df = pd.DataFrame({"a": vals, "b": range(50)})
    warns = profiler.sample_size_warnings(df)
    assert any("'a'" in w for w in warns) and not any("'b'" in w for w in warns)


def test_distribution_stats_basic():
    s = pd.Series(np.random.default_rng(0).normal(10, 2, 200))
    d = profiler.distribution_stats(s)
    assert d["n"] == 200 and abs(d["mean"] - 10) < 0.5
    assert d["shapiro_p"] is not None


def test_distribution_stats_constant_and_empty():
    assert profiler.distribution_stats(pd.Series([5, 5, 5, 5]))["skew"] is None
    assert profiler.distribution_stats(pd.Series([], dtype=float)) == {"n": 0}


def test_profile_dataframe_keys():
    df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"], "c": [1, 1, 1]})
    p = profiler.profile_dataframe(df)
    assert p["numeric_columns"] == ["a", "c"]
    assert p["constant_columns"] == ["c"]
    assert p["n_rows"] == 3


def test_load_csv_empty_raises(tmp_path):
    f = tmp_path / "e.csv"
    f.write_text("a,b\n")
    with pytest.raises(ValueError):
        profiler.load_csv(f)
