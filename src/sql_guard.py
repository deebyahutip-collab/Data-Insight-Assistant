"""Read-only SQL execution over the uploaded data with DuckDB.

Defence in depth:
  1. Lexical validation: exactly one statement, must start with SELECT,
     no DDL/DML/admin keywords, no file/system table functions.
  2. Data is copied into an in-memory DuckDB table `data`.
  3. External access is disabled and the configuration is locked *before*
     the user query runs, so even a missed pattern cannot read files or
     change settings.
  4. Results are capped at `max_rows`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import duckdb
import pandas as pd

TABLE_NAME = "data"
DEFAULT_MAX_ROWS = 1000


class SQLValidationError(ValueError):
    """Raised when a query is not an allowed single read-only SELECT."""


_FORBIDDEN_KEYWORDS = re.compile(
    r"\b(insert|update|delete|drop|alter|create|attach|detach|copy|pragma|install|load|"
    r"export|import|call|truncate|vacuum|checkpoint|grant|revoke|set|reset)\b",
    re.I,
)
_FORBIDDEN_FUNCTIONS = re.compile(
    r"\b(read_\w*|\w+_scan|glob|query|query_table|sniff_csv|getenv|current_setting|"
    r"duckdb_\w+|pragma_\w+|write_\w*)\b",
    re.I,
)
_STRING_SOURCE = re.compile(r"\b(from|join)\s*''", re.I)  # FROM 'file.csv'


def _lex(sql: str) -> tuple[str, str]:
    """Return (masked, executable).

    masked: comments removed, string literals blanked -> safe for keyword checks.
    executable: comments removed, literals intact -> safe to run.
    """
    masked: list[str] = []
    execu: list[str] = []
    i, n = 0, len(sql)
    while i < n:
        c = sql[i]
        if c in ("'", '"'):
            j = i + 1
            while True:
                if j >= n:
                    raise SQLValidationError("Unterminated quote in query.")
                if sql[j] == c:
                    if j + 1 < n and sql[j + 1] == c:  # doubled quote escape
                        j += 2
                        continue
                    break
                j += 1
            literal = sql[i : j + 1]
            execu.append(literal)
            masked.append("''" if c == "'" else '"x"')
            i = j + 1
        elif sql.startswith("--", i):
            while i < n and sql[i] != "\n":
                i += 1
        elif sql.startswith("/*", i):
            end = sql.find("*/", i + 2)
            if end == -1:
                raise SQLValidationError("Unterminated block comment.")
            masked.append(" ")
            execu.append(" ")
            i = end + 2
        else:
            masked.append(c)
            execu.append(c)
            i += 1
    return "".join(masked), "".join(execu)


def validate_select_only(sql: str) -> str:
    """Validate and return the executable query (comments and trailing ';' stripped)."""
    if not sql or not sql.strip():
        raise SQLValidationError("Query is empty.")
    masked, execu = _lex(sql)
    masked = masked.strip().rstrip(";").strip()
    execu = execu.strip().rstrip(";").strip()
    if not masked:
        raise SQLValidationError("Query is empty.")
    if ";" in masked:
        raise SQLValidationError("Only a single statement is allowed.")
    if not re.match(r"select\b", masked, re.I):
        raise SQLValidationError("Only SELECT queries are allowed.")
    m = _FORBIDDEN_KEYWORDS.search(masked)
    if m:
        raise SQLValidationError(f"Keyword not allowed: {m.group(0).upper()}")
    m = _FORBIDDEN_FUNCTIONS.search(masked)
    if m:
        raise SQLValidationError(f"Function not allowed: {m.group(0)}")
    if _STRING_SOURCE.search(masked):
        raise SQLValidationError("Reading from files is not allowed.")
    return execu


@dataclass
class QueryResult:
    df: pd.DataFrame
    truncated: bool


def run_readonly_query(df: pd.DataFrame, sql: str, max_rows: int = DEFAULT_MAX_ROWS) -> QueryResult:
    """Validate then execute `sql` against `df` (exposed as table `data`)."""
    query = validate_select_only(sql)
    con = duckdb.connect(":memory:")
    try:
        con.register("_src", df)
        con.execute(f"CREATE TABLE {TABLE_NAME} AS SELECT * FROM _src")
        con.unregister("_src")
        con.execute("SET enable_external_access=false")
        con.execute("SET lock_configuration=true")
        try:
            out = con.execute(f"SELECT * FROM ({query}) AS q LIMIT {int(max_rows) + 1}").df()
        except duckdb.Error as exc:
            raise SQLValidationError(f"SQL error: {exc}") from exc
    finally:
        con.close()
    truncated = len(out) > max_rows
    return QueryResult(out.head(max_rows), truncated)
