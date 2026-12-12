# Data Insight Assistant — Generative AI Analytics App

A Streamlit app that profiles an uploaded CSV, flags statistical outliers, explains the findings in plain
English with the Gemini API (with a deterministic fallback), and lets you query the data with safe,
read-only SQL.

**Stack:** Python · Streamlit · Pandas · SciPy · DuckDB · Gemini API · Matplotlib

## Features

| Area | What it does |
|---|---|
| Data profiling | Missing values (count and %), exact duplicate rows, constant columns, small-sample warnings (<30 rows, or <30 non-null values in a column) |
| Distribution analysis | Histogram, box plot, mean/median/std/quartiles, skewness, kurtosis, Shapiro-Wilk normality test (n ≤ 5000) |
| Outlier detection | Z-score method via `scipy.stats.zscore`, adjustable threshold, per-column summary, flagged rows with their z-scores |
| AI explanations | Gemini writes a short business-friendly summary from **computed statistics only**; rule-based fallback if there is no key, the call fails, or the answer is not grounded |
| Safe SQL | Single read-only `SELECT` over the data (table `data`) executed in an in-memory DuckDB |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # optional: add GEMINI_API_KEY
streamlit run app.py
```

Tick **Use sample dataset** in the sidebar to try it immediately (`sample_data/sales_sample.csv`
contains planted outliers, missing values and duplicates).

Run the tests:

```bash
python -m pytest -q
```

## Project layout

```
app.py                 Streamlit UI (5 tabs)
src/profiler.py        Missing values, duplicates, small samples, distribution stats
src/outliers.py        Z-score outlier detection (SciPy)
src/explain.py         Payload builder, constrained prompt, Gemini call, grounding check, fallback
src/sql_guard.py       Single-SELECT validator + locked-down DuckDB execution
tests/                 pytest unit tests (profiling, outliers, SQL guard, explanations)
sample_data/           Demo CSV
```

## Methods

**Missing values / duplicates.** `DataFrame.isna()` per column; duplicates are rows identical in *every*
column to an earlier row.

**Small samples.** A dataset with fewer than 30 rows, or a column with fewer than 30 non-null values, is flagged,
because means, standard deviations and normality tests become unstable.

**Distributions.** Sample skewness and excess kurtosis (bias-corrected, SciPy) plus the Shapiro-Wilk test.
A p-value below 0.05 is reported as "deviates from normal".

**Outliers.** Population z-score `z = (x − μ) / σ` computed on non-null values; a value is a candidate outlier
when `|z| > threshold` (default 3). Constant columns and columns with fewer than 3 values are not scored.

## How the AI explanation stays grounded

1. **Statistics only.** `build_payload()` condenses the profile into a small JSON of aggregates (counts,
   percentages, top columns). Raw rows are never sent.
2. **Constrained prompt.** The prompt tells the model to use only the JSON, not to invent causes or
   calculate new numbers, to stay under 150 words, and to say "not computed" when unsure.
3. **Output check.** Numbers in the reply are compared with the supplied statistics; anything unmatched
   triggers the fallback.
4. **Rule-based fallback.** `rule_based_explanation()` produces a deterministic summary when there is no API
   key, the API errors, the reply is empty, or the check fails. The UI shows which source produced the text.

Configure via environment variables (or the sidebar): `GEMINI_API_KEY`, optional `GEMINI_MODEL`
(default `gemini-2.5-flash`).

## SQL safety model

Only one `SELECT` statement is accepted. Protection is layered:

1. **Validation** — comments and string literals are lexed out first, so `;` or `DROP` inside a string is
   harmless. Rejected: multiple statements, anything not starting with `SELECT`, DDL/DML/admin keywords
   (`INSERT`, `UPDATE`, `DELETE`, `DROP`, `CREATE`, `ATTACH`, `COPY`, `PRAGMA`, `SET`, …), file/system table
   functions (`read_*`, `*_scan`, `glob`, …) and `FROM 'file.csv'`.
2. **Isolation** — data is copied into a fresh in-memory DuckDB; the uploaded DataFrame is never modified.
3. **Lock-down** — `enable_external_access=false` and `lock_configuration=true` are set before the query runs.
4. **Result cap** — output is wrapped in `LIMIT` (default 1000 rows) and flagged as truncated.

## Limitations

- Z-scores assume roughly symmetric data and are themselves distorted by extreme values; skewed columns may
  produce many false flags. With *n* points, |z| can never exceed (n−1)/√n, so tiny samples cannot be flagged
  (shown as `can_flag = False`). Consider IQR or robust (median/MAD) methods for skewed data.
- Flagged outliers are review candidates, not errors.
- The number check on LLM output is heuristic: it catches invented figures but not wrong wording or
  misleading interpretation.
- The keyword blocklist is intentionally strict and can reject legitimate queries that use words such as
  `set`, `load` or `export` as unquoted identifiers — wrap such column names in double quotes.
- Wide/complex queries have no execution timeout; very large uploads are bound by memory.
- Duplicate detection is exact-match only (no fuzzy matching). Only CSV input is supported.
- Statistics describe the uploaded file only; they do not establish causation.
