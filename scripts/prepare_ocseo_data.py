"""Prepare extra DA-OCSEO data in the repo's parquet layout (data/verl/<name>/<split>.parquet).

Primary pilot (DeepMath, Qwen3-1.7B) trains on the shipped `deepmath_filtered_level5_7`
(`python scripts/download_data.py --all`). This script adds:
  * MATH-500 (HuggingFaceH4/MATH-500) to the eval set:
        amc23+aime24+aime25+math500/val.parquet   (primary pilot)
        math500+aime24+aime25/val.parquet         (secondary, proposal §8 protocol)
  * DAPO-Math-17k (BytedTsinghua-SIA/DAPO-Math-17k), deduplicated, for the secondary
    Qwen2.5-Math-1.5B setup:  dapo_math_17k/train.parquet

DAPO ships its own "Answer: $Answer" instruction; it is stripped so the repo's
`\\boxed{}` rollout prompt (rebuilt from extra_info.problem) matches the verifier.

Usage:
    python scripts/download_data.py --dataset amc23+aime24+aime25 --split val
    python scripts/prepare_ocseo_data.py --out data/verl
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

DAPO_REPO = "BytedTsinghua-SIA/DAPO-Math-17k"
MATH500_REPO = "HuggingFaceH4/MATH-500"
SHIPPED_VAL = "amc23+aime24+aime25"

_DAPO_PREFIX = "Solve the following math problem step by step. The last line of your response should be of the form Answer: $Answer (without quotes) where $Answer is the answer to the problem."
_DAPO_SUFFIX = 'Remember to put your answer on its own line after "Answer:".'
COLUMNS = ["data_source", "prompt", "ability", "reward_model", "extra_info"]


def _strip_dapo_instruction(text: str) -> str:
    text = text.strip()
    if text.startswith(_DAPO_PREFIX):
        text = text[len(_DAPO_PREFIX):]
    if text.endswith(_DAPO_SUFFIX):
        text = text[: -len(_DAPO_SUFFIX)]
    return text.strip()


def _row(data_source, problem, answer, solution, index):
    return {
        "data_source": data_source,
        "prompt": [{"role": "user", "content": problem}],
        "ability": "MATH",
        "reward_model": {"ground_truth": str(answer), "style": "rule"},
        "extra_info": {"index": index, "problem": problem, "solution": solution},
    }


def normalize_dapo_rows(rows) -> list[dict]:
    """Deduplicate DAPO's repeated rows by problem text and strip its answer-format instruction."""
    out, seen = [], set()
    for r in rows:
        prompt = r["prompt"]
        content = prompt if isinstance(prompt, str) else prompt[0]["content"]
        problem = _strip_dapo_instruction(str(content))
        if not problem or problem in seen:
            continue
        seen.add(problem)
        out.append(_row("dapo_math_17k", problem, r["reward_model"]["ground_truth"], "", len(out)))
    return out


def normalize_math500_rows(rows) -> list[dict]:
    return [_row("math500", r["problem"], r["answer"], r.get("solution", ""), i) for i, r in enumerate(rows)]


def combine_val(shipped: pd.DataFrame, math500_rows: list[dict], keep) -> pd.DataFrame:
    kept = shipped[shipped["data_source"].isin(list(keep))][COLUMNS]
    return pd.concat([kept, pd.DataFrame(math500_rows)[COLUMNS]], ignore_index=True)


def _write(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    print(f"wrote {len(df):>6} rows -> {path}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/verl", type=Path)
    ap.add_argument("--skip-dapo", action="store_true", help="only build the eval sets")
    args = ap.parse_args(argv)

    from datasets import load_dataset

    shipped_path = args.out / SHIPPED_VAL / "val.parquet"
    if not shipped_path.exists():
        print(f"missing {shipped_path}; run: python scripts/download_data.py --dataset {SHIPPED_VAL} --split val",
              file=sys.stderr)
        return 1
    shipped = pd.read_parquet(shipped_path)
    m500 = normalize_math500_rows(load_dataset(MATH500_REPO, split="test"))
    _write(combine_val(shipped, m500, keep=("amc23", "aime24", "aime25")),
           args.out / "amc23+aime24+aime25+math500" / "val.parquet")
    _write(combine_val(shipped, m500, keep=("aime24", "aime25")), args.out / "math500+aime24+aime25" / "val.parquet")

    if not args.skip_dapo:
        dapo = normalize_dapo_rows(load_dataset(DAPO_REPO, split="train"))
        _write(pd.DataFrame(dapo)[COLUMNS], args.out / "dapo_math_17k" / "train.parquet")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
