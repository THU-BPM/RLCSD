"""Data prep for DAPO-Math-17k (secondary setup) and MATH-500 (added eval set)."""

import importlib.util
import pathlib

import pandas as pd

_SPEC = importlib.util.spec_from_file_location(
    "prepare_ocseo_data", pathlib.Path(__file__).resolve().parents[2] / "scripts" / "prepare_ocseo_data.py")
prep = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(prep)

DAPO_PREFIX = ("Solve the following math problem step by step. The last line of your response should be of the "
               "form Answer: $Answer (without quotes) where $Answer is the answer to the problem.\n\n")
DAPO_SUFFIX = "\n\nRemember to put your answer on its own line after \"Answer:\"."


def _dapo(problem, answer):
    return {"data_source": "math_dapo", "prompt": [{"role": "user", "content": DAPO_PREFIX + problem + DAPO_SUFFIX}],
            "ability": "MATH", "reward_model": {"ground_truth": answer, "style": "rule-lighteval/MATH_v2"},
            "extra_info": {"index": "x"}}


def test_prepare_dapo_dedupe_and_prompt():
    rows = [_dapo("What is 1+1?", "2"), _dapo("What is 1+1?", "2"), _dapo("Find x if x^2=9, x>0.", "3")]
    out = prep.normalize_dapo_rows(rows)
    assert len(out) == 2
    for r in out:
        assert r["data_source"] == "dapo_math_17k"
        content = r["prompt"][0]["content"]
        assert "Answer:" not in content and "Remember" not in content
        assert r["extra_info"]["problem"] == content
        assert r["extra_info"]["solution"] == ""
    assert [r["reward_model"]["ground_truth"] for r in out] == ["2", "3"]
    assert [r["extra_info"]["index"] for r in out] == [0, 1]


def test_math500_rows_have_solution():
    rows = [{"problem": "Compute 2+3.", "solution": "2+3=5, so \\boxed{5}.", "answer": "5",
             "subject": "Algebra", "level": 1, "unique_id": "test/algebra/1.json"}]
    out = prep.normalize_math500_rows(rows)
    assert out[0]["data_source"] == "math500"
    assert out[0]["reward_model"]["ground_truth"] == "5"
    assert out[0]["extra_info"]["solution"].startswith("2+3=5")
    assert out[0]["extra_info"]["problem"] == "Compute 2+3."
    assert out[0]["prompt"] == [{"role": "user", "content": "Compute 2+3."}]


def test_combine_val_keeps_requested_sources():
    shipped = pd.DataFrame([
        {"data_source": s, "prompt": [{"role": "user", "content": s}], "ability": "MATH",
         "reward_model": {"ground_truth": "1", "style": "rule"}, "extra_info": {"index": i, "problem": s}}
        for i, s in enumerate(["amc23", "aime24", "aime25"])
    ])
    m500 = prep.normalize_math500_rows([{"problem": "p", "solution": "s", "answer": "1"}])
    df = prep.combine_val(shipped, m500, keep=("aime24", "aime25"))
    assert sorted(df.data_source.tolist()) == ["aime24", "aime25", "math500"]
    assert set(df.columns) == {"data_source", "prompt", "ability", "reward_model", "extra_info"}
