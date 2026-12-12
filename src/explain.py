"""Business-friendly explanations.

Gemini only ever sees *computed statistics* (never raw rows). Its answer is
checked against those statistics; on any failure we use a deterministic
rule-based explanation instead.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Callable, Optional

import pandas as pd

DEFAULT_MODEL = "gemini-2.5-flash"

SYSTEM_RULES = """You are a careful data analyst writing for business readers.
Summarise the dataset findings in the JSON below.

STRICT RULES:
1. Use ONLY facts present in the JSON. Do not invent column meanings, causes, or numbers.
2. Do not calculate new numbers. Quote values exactly as given (rounding is fine).
3. Plain language, no jargon; if you must use a term, explain it in a few words.
4. Output 3-5 short bullet points, then one line starting with "Next step:". Max 150 words.
5. If something was not computed, say it was not computed instead of guessing.
6. Remind the reader that z-score outliers are candidates to review, not confirmed errors.
"""


@dataclass
class Explanation:
    text: str
    source: str  # "gemini" or "rule-based"
    note: str = ""  # why a fallback was used, if it was


# ---------------------------------------------------------------- payload
def build_payload(profile: dict, outlier_df: pd.DataFrame, threshold: float, top_n: int = 5) -> dict:
    """Condense computed statistics into the only data the LLM may see."""
    missing = sorted(profile["missing"], key=lambda r: -r["missing"])[:top_n]
    skewed = [
        {"column": c, "skew": d["skew"]}
        for c, d in profile["distributions"].items()
        if d.get("skew") is not None and abs(d["skew"]) > 1
    ]
    skewed = sorted(skewed, key=lambda r: -abs(r["skew"]))[:top_n]
    flagged = outlier_df[outlier_df["outliers"] > 0].sort_values("outliers", ascending=False).head(top_n)
    return {
        "rows": profile["n_rows"],
        "columns": profile["n_cols"],
        "total_missing_cells": profile["total_missing_cells"],
        "columns_with_missing": missing,
        "duplicate_rows": profile["duplicates"]["duplicate_rows"],
        "duplicate_pct": profile["duplicates"]["duplicate_pct"],
        "constant_columns": profile["constant_columns"],
        "warnings": profile["warnings"],
        "z_threshold": threshold,
        "columns_with_outliers": flagged[["column", "outliers", "outlier_pct"]].to_dict("records"),
        "strongly_skewed_columns": skewed,
    }


def build_prompt(payload: dict) -> str:
    return f"{SYSTEM_RULES}\nDATASET FINDINGS (JSON):\n{json.dumps(payload, indent=2, default=str)}"


# --------------------------------------------------------------- fallback
def rule_based_explanation(payload: dict) -> str:
    lines = [f"- The dataset has {payload['rows']:,} rows and {payload['columns']} columns."]
    for w in payload["warnings"][:3]:
        lines.append(f"- Caution: {w}")

    if payload["total_missing_cells"]:
        worst = payload["columns_with_missing"][0]
        lines.append(
            f"- {payload['total_missing_cells']:,} cells are empty; the most affected column is "
            f"'{worst['column']}' ({worst['missing_pct']}% missing)."
        )
    else:
        lines.append("- No missing values were found.")

    if payload["duplicate_rows"]:
        lines.append(
            f"- {payload['duplicate_rows']:,} rows ({payload['duplicate_pct']}%) are exact duplicates and may double-count results."
        )
    else:
        lines.append("- No duplicate rows were found.")

    if payload["columns_with_outliers"]:
        o = payload["columns_with_outliers"][0]
        lines.append(
            f"- '{o['column']}' has the most unusual values: {o['outliers']} "
            f"({o['outlier_pct']}%) lie more than {payload['z_threshold']} standard deviations from the average. "
            "These are candidates to review, not confirmed errors."
        )
    else:
        lines.append(f"- No values exceeded the z-score threshold of {payload['z_threshold']}.")

    if payload["strongly_skewed_columns"]:
        s = payload["strongly_skewed_columns"][0]
        lines.append(
            f"- '{s['column']}' is strongly skewed (skew {s['skew']}), so the average may be misleading; consider the median."
        )

    if payload["total_missing_cells"] or payload["duplicate_rows"]:
        step = "clean missing values and duplicates before drawing conclusions."
    elif payload["columns_with_outliers"]:
        step = "review the flagged unusual values with the data owner."
    else:
        step = "proceed to deeper analysis; basic quality checks look clean."
    lines.append(f"Next step: {step}")
    return "\n".join(lines)


# ----------------------------------------------------------- grounding check
_NUM = re.compile(r"\d+(?:\.\d+)?")


def _numbers_in(obj) -> list[float]:
    return [float(x) for x in _NUM.findall(json.dumps(obj, default=str).replace(",", ""))]


def ungrounded_numbers(text: str, payload: dict) -> list[str]:
    """Numbers in the model's answer that do not match any supplied statistic."""
    allowed = _numbers_in(payload)
    bad = []
    cleaned = re.sub(r"(?<=\d),(?=\d{3})", "", text)
    cleaned = re.sub(r"(?m)^\s*\d+[.)]\s", "", cleaned)  # list numbering
    for tok in _NUM.findall(cleaned):
        x = float(tok)
        if x.is_integer() and x <= 5:
            continue  # "3 bullets", "top 3"
        if not any(abs(x - a) <= (0.5 if a >= 10 else 0.051) for a in allowed):
            bad.append(tok)
    return bad


# ------------------------------------------------------------------ Gemini
def _call_gemini(prompt: str, api_key: str, model: Optional[str] = None) -> str:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    resp = client.models.generate_content(
        model=model or os.getenv("GEMINI_MODEL", DEFAULT_MODEL),
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.2, max_output_tokens=2048),
    )
    text = (resp.text or "").strip()
    if not text:
        raise RuntimeError("Gemini returned an empty response.")
    return text


def generate_explanation(
    payload: dict,
    api_key: Optional[str] = None,
    generator: Optional[Callable[[str], str]] = None,
) -> Explanation:
    """Try Gemini; fall back to rule-based text on any problem."""
    fallback = rule_based_explanation(payload)
    if generator is None:
        if not api_key:
            return Explanation(fallback, "rule-based", "No Gemini API key provided.")
        generator = lambda p: _call_gemini(p, api_key)  # noqa: E731
    try:
        text = generator(build_prompt(payload)).strip()
    except Exception as exc:  # network, quota, auth, SDK errors...
        return Explanation(fallback, "rule-based", f"Gemini call failed: {type(exc).__name__}")
    if not text:
        return Explanation(fallback, "rule-based", "Gemini returned empty text.")
    bad = ungrounded_numbers(text, payload)
    if bad:
        return Explanation(
            fallback, "rule-based", f"Gemini output contained numbers not in the statistics: {', '.join(bad[:5])}"
        )
    return Explanation(text, "gemini")
