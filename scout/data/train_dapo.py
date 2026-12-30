# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""GRPO training set of the Qwen3-8B-DAPO teacher: DAPO-Math-17k as ``dapo_math.parquet``.

The source repeats each problem many times; the first occurrence is kept (17,398 problems). The DAPO "Answer:"
wrapper is replaced by a boxed-answer instruction, and the rows are tagged with the MATH data source so that verl's
default reward grades them with its boxed-answer grader, as for the paper's teacher.

    python -m scout.data.train_dapo --out-dir DIR
"""

import pandas as pd
from huggingface_hub import hf_hub_download

from .common import out_dir_arg, row, save

REVISION = "65877096c24ffa7abc4e4fa5edb95cf3413a5674"
PREFIX = (
    "Solve the following math problem step by step. The last line of your response should be of the form "
    "Answer: $Answer (without quotes) where $Answer is the answer to the problem.\n\n"
)
SUFFIX = '\n\nRemember to put your answer on its own line after "Answer:".'
INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."


def build() -> list[dict]:
    path = hf_hub_download(
        "BytedTsinghua-SIA/DAPO-Math-17k", "data/dapo-math-17k.parquet", repo_type="dataset", revision=REVISION
    )
    rows, seen = [], set()
    for r in pd.read_parquet(path).itertuples():
        content = r.prompt[0]["content"]
        if content in seen:
            continue
        seen.add(content)
        if not (content.startswith(PREFIX) and content.endswith(SUFFIX)):
            raise ValueError(f"unexpected DAPO prompt format: {content[:80]!r}")
        problem = content[len(PREFIX) : -len(SUFFIX)].strip()
        gt = r.reward_model["ground_truth"]
        prompt = f"{problem} {INSTRUCTION}"
        rows.append(row("DigitalLearningGmbH/MATH-lighteval", "math", prompt, gt, split="train", index=len(rows)))
    return rows


if __name__ == "__main__":
    out_dir = out_dir_arg(__doc__)
    save(build(), out_dir, "dapo_math")
