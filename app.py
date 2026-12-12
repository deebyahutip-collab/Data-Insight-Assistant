"""Data Insight Assistant - Streamlit app."""
from __future__ import annotations

import os

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv is optional at runtime
    pass

from src import explain, outliers, profiler, sql_guard

st.set_page_config(page_title="Data Insight Assistant", page_icon="📊", layout="wide")
st.title("📊 Data Insight Assistant")
st.caption("Upload a CSV to profile data quality, spot outliers, get plain-English insights and run safe SQL.")


@st.cache_data(show_spinner=False)
def _load(file_bytes: bytes) -> pd.DataFrame:
    import io

    return profiler.load_csv(io.BytesIO(file_bytes))


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Settings")
    uploaded = st.file_uploader("CSV file", type=["csv"])
    use_sample = st.checkbox("Use sample dataset", value=uploaded is None)
    threshold = st.slider("Z-score threshold", 1.5, 5.0, 3.0, 0.1)
    st.divider()
    use_gemini = st.checkbox("Use Gemini for explanations", value=bool(os.getenv("GEMINI_API_KEY")))
    api_key = ""
    if use_gemini:
        api_key = st.text_input("Gemini API key", value=os.getenv("GEMINI_API_KEY", ""), type="password")
        st.caption("Only computed statistics are sent - never your raw rows.")

# --------------------------------------------------------------------- data
df = None
try:
    if uploaded is not None:
        df = _load(uploaded.getvalue())
    elif use_sample:
        df = profiler.load_csv(os.path.join(os.path.dirname(__file__), "sample_data", "sales_sample.csv"))
except Exception as exc:
    st.error(f"Could not read the CSV: {exc}")

if df is None:
    st.info("Upload a CSV file or tick 'Use sample dataset' to begin.")
    st.stop()

profile = profiler.profile_dataframe(df)
summary = outliers.outlier_summary(df, threshold)
num_cols = profile["numeric_columns"]

tab_profile, tab_dist, tab_out, tab_ai, tab_sql = st.tabs(
    ["Profile", "Distributions", "Outliers", "AI insights", "SQL"]
)

# ------------------------------------------------------------------ profile
with tab_profile:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{profile['n_rows']:,}")
    c2.metric("Columns", profile["n_cols"])
    c3.metric("Missing cells", f"{profile['total_missing_cells']:,}")
    c4.metric("Duplicate rows", f"{profile['duplicates']['duplicate_rows']:,}")

    for w in profile["warnings"]:
        st.warning(w)
    if profile["constant_columns"]:
        st.info("Constant columns (single value): " + ", ".join(profile["constant_columns"]))

    st.subheader("Missing values")
    miss = profiler.missing_values(df)
    st.dataframe(miss, hide_index=True)

    st.subheader("Preview")
    st.dataframe(df.head(50))

# ------------------------------------------------------------ distributions
with tab_dist:
    if not num_cols:
        st.info("No numeric columns found.")
    else:
        col = st.selectbox("Numeric column", num_cols, key="dist_col")
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        left, right = st.columns(2)
        with left:
            fig, ax = plt.subplots(figsize=(5, 3.5))
            ax.hist(s, bins=min(30, max(5, int(len(s) ** 0.5))), color="#4C78A8", edgecolor="white")
            ax.set_title(f"Histogram - {col}")
            ax.set_xlabel(col)
            ax.set_ylabel("Count")
            st.pyplot(fig)
            plt.close(fig)
        with right:
            fig, ax = plt.subplots(figsize=(5, 3.5))
            ax.boxplot(s)
            ax.set_title(f"Box plot - {col}")
            st.pyplot(fig)
            plt.close(fig)
        stats_df = pd.Series(profile["distributions"][col]).rename("value").to_frame()
        st.dataframe(stats_df)
        p = profile["distributions"][col].get("shapiro_p")
        if p is not None:
            st.caption(
                f"Shapiro-Wilk p = {p}: " + ("data deviates from a normal distribution." if p < 0.05 else "no strong evidence against normality.")
            )

# ----------------------------------------------------------------- outliers
with tab_out:
    st.write(f"Values with |z| > **{threshold}** are flagged as outlier *candidates*.")
    st.dataframe(summary, hide_index=True)
    if (~summary["can_flag"]).any():
        st.caption("`can_flag = False`: too few values for any |z| to exceed the threshold.")
    if num_cols:
        col = st.selectbox("Inspect column", num_cols, key="out_col")
        z = outliers.zscores(df[col])
        fig, ax = plt.subplots(figsize=(8, 3.5))
        mask = z.abs() > threshold
        ax.scatter(df.index[~mask], df.loc[~mask, col], s=12, color="#4C78A8", label="normal")
        ax.scatter(df.index[mask], df.loc[mask, col], s=28, color="#E45756", label="outlier")
        ax.set_xlabel("Row index")
        ax.set_ylabel(col)
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)
        flagged = outliers.outlier_rows(df, col, threshold)
        st.write(f"{len(flagged)} flagged row(s)")
        if len(flagged):
            st.dataframe(flagged)

# ---------------------------------------------------------------------- AI
with tab_ai:
    payload = explain.build_payload(profile, summary, threshold)
    if st.button("Generate insights", type="primary"):
        with st.spinner("Writing explanation..."):
            result = explain.generate_explanation(payload, api_key=api_key if use_gemini else None)
        st.session_state["explanation"] = result
    result = st.session_state.get("explanation")
    if result:
        st.markdown(result.text)
        st.caption(f"Source: {result.source}" + (f" - {result.note}" if result.note else ""))
    with st.expander("Statistics the model is allowed to see"):
        st.json(payload)

# ---------------------------------------------------------------------- SQL
with tab_sql:
    st.write(f"Query your data as table `{sql_guard.TABLE_NAME}` - a **single read-only SELECT** only.")
    st.caption("Quote column names that contain spaces, e.g. SELECT \"Unit Price\" FROM data")
    schema = pd.DataFrame({"column": df.columns, "type": [str(t) for t in df.dtypes]})
    with st.expander("Schema"):
        st.dataframe(schema, hide_index=True)
    query = st.text_area("SQL", value=f"SELECT * FROM {sql_guard.TABLE_NAME} LIMIT 10", height=120)
    if st.button("Run query"):
        try:
            res = sql_guard.run_readonly_query(df, query)
            st.dataframe(res.df)
            msg = f"{len(res.df)} row(s)"
            if res.truncated:
                msg += f" (truncated to {sql_guard.DEFAULT_MAX_ROWS})"
            st.caption(msg)
        except sql_guard.SQLValidationError as exc:
            st.error(str(exc))
