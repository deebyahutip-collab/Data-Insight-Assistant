import pandas as pd
import pytest

from src.sql_guard import SQLValidationError, run_readonly_query, validate_select_only

DF = pd.DataFrame({"a": [1, 2, 3, 4], "b": ["x", "y", "x", "z"]})


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM data",
        "select a from data where b = 'x';",
        "SELECT ';' AS semi FROM data",
        "SELECT a FROM data -- trailing comment",
        "SELECT /* c */ a FROM data",
        "SELECT b, COUNT(*) FROM data GROUP BY b ORDER BY 2 DESC",
        "SELECT * FROM data WHERE b = 'DROP TABLE data'",
    ],
)
def test_valid_queries_pass(sql):
    assert validate_select_only(sql)


@pytest.mark.parametrize(
    "sql",
    [
        "",
        "   ",
        "DROP TABLE data",
        "DELETE FROM data",
        "INSERT INTO data VALUES (1,'x')",
        "UPDATE data SET a = 1",
        "CREATE TABLE t AS SELECT 1",
        "SELECT 1; SELECT 2",
        "SELECT 1; DROP TABLE data",
        "SELECT * FROM read_csv('/etc/passwd')",
        "SELECT * FROM 'secret.csv'",
        "SELECT * FROM glob('*')",
        "ATTACH 'x.db'",
        "COPY data TO 'out.csv'",
        "PRAGMA database_list",
        "SET enable_external_access=true",
        "-- hi\nDROP TABLE data",
        "WITH x AS (SELECT 1) SELECT * FROM x",
        "SELECT 'unterminated",
    ],
)
def test_invalid_queries_rejected(sql):
    with pytest.raises(SQLValidationError):
        validate_select_only(sql)


def test_executes_and_returns_rows():
    res = run_readonly_query(DF, "SELECT b, SUM(a) AS total FROM data GROUP BY b ORDER BY b")
    assert list(res.df["b"]) == ["x", "y", "z"]
    assert list(res.df["total"]) == [4, 2, 4]
    assert not res.truncated


def test_trailing_line_comment_does_not_break_wrapper():
    assert len(run_readonly_query(DF, "SELECT * FROM data -- note").df) == 4


def test_row_cap_and_truncation_flag():
    res = run_readonly_query(DF, "SELECT * FROM data", max_rows=2)
    assert len(res.df) == 2 and res.truncated


def test_source_dataframe_not_modified():
    before = DF.copy()
    run_readonly_query(DF, "SELECT * FROM data")
    pd.testing.assert_frame_equal(DF, before)


def test_runtime_errors_become_validation_errors():
    with pytest.raises(SQLValidationError):
        run_readonly_query(DF, "SELECT nope FROM data")


def test_file_access_blocked_even_if_regex_missed(tmp_path):
    f = tmp_path / "x.csv"
    f.write_text("a\n1\n")
    with pytest.raises(SQLValidationError):
        run_readonly_query(DF, f"SELECT * FROM \"{f}\"")
