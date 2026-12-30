# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Math training set: OpenR1-Math-46K-8192 as ``openr1_math.parquet``.

The source's R1 system prompt is dropped and the user turn becomes the problem plus the boxed-answer instruction.
Rows with an empty or bare-letter (multiple-choice) ground truth are removed.

    python -m scout.data.train_math --out-dir DIR
"""

import re

import pandas as pd
from huggingface_hub import hf_hub_download

from .common import math_prompt, out_dir_arg, row, save

BARE_LETTER = re.compile(r"^[A-Ea-e]$")
REVISION = "bd025079093aec0409f535a5b2cae1c28019d917"


def build() -> list[dict]:
    path = hf_hub_download("Elliott/Openr1-Math-46k-8192", "openr1.parquet", repo_type="dataset", revision=REVISION)
    df = pd.read_parquet(path)
    rows = []
    for i, r in df.iterrows():
        gt = str(r["reward_model"].get("ground_truth", "")).strip()
        users = [m for m in r["prompt"] if m["role"] == "user"]
        if not gt or gt.lower() == "none" or BARE_LETTER.match(gt) or not users:
            continue
        problem = users[-1]["content"].strip()
        rows.append(
            row(
                "openr1_math",
                "math",
                math_prompt(problem),
                gt,
                split="train",
                index=int(i),
                orig_source=str(r["data_source"]),
            )
        )
    return rows


if __name__ == "__main__":
    out_dir = out_dir_arg(__doc__)
    save(build(), out_dir, "openr1_math")
