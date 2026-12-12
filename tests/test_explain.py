import pandas as pd

from src import explain, outliers, profiler


def _payload():
    df = pd.DataFrame(
        {
            "x": list(range(60)) + [1000],
            "y": [None] * 10 + list(range(51)),
        }
    )
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    prof = profiler.profile_dataframe(df)
    summ = outliers.outlier_summary(df, 3.0)
    return explain.build_payload(prof, summ, 3.0)


def test_payload_contains_only_aggregates():
    p = _payload()
    assert p["duplicate_rows"] == 1
    assert p["columns_with_outliers"][0]["column"] == "x"
    assert "data" not in p and "rows_data" not in p


def test_prompt_has_constraints_and_json():
    prompt = explain.build_prompt(_payload())
    assert "ONLY facts" in prompt and '"duplicate_rows"' in prompt


def test_no_key_uses_fallback():
    r = explain.generate_explanation(_payload(), api_key=None)
    assert r.source == "rule-based" and "Next step" in r.text and r.note


def test_gemini_success_path():
    p = _payload()
    good = f"- The data has {p['rows']} rows.\nNext step: review flagged values."
    r = explain.generate_explanation(p, generator=lambda prompt: good)
    assert r.source == "gemini" and r.text == good


def test_gemini_exception_falls_back():
    def boom(_):
        raise RuntimeError("quota")

    r = explain.generate_explanation(_payload(), generator=boom)
    assert r.source == "rule-based" and "RuntimeError" in r.note


def test_ungrounded_numbers_trigger_fallback():
    r = explain.generate_explanation(_payload(), generator=lambda _: "- Revenue grew 87342 percent.")
    assert r.source == "rule-based" and "87342" in r.note


def test_empty_response_falls_back():
    r = explain.generate_explanation(_payload(), generator=lambda _: "   ")
    assert r.source == "rule-based"


def test_rule_based_clean_dataset():
    df = pd.DataFrame({"a": list(range(40)), "b": list(range(40, 80))})
    payload = explain.build_payload(
        profiler.profile_dataframe(df), outliers.outlier_summary(df, 3.0), 3.0
    )
    text = explain.rule_based_explanation(payload)
    assert "No missing values" in text and "No duplicate rows" in text
