# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Code training set: the TACO-Verified subset of DeepCoder-Preview-Dataset as ``taco.parquet``, plus a fixed
128-problem sample of it, ``taco_val.parquet``, for in-training validation (a progress monitor, not the evaluation).

Stdin problems keep their tests and get the stdin prompt. Call-based problems get the starter-code prompt with a
signature synthesised from the test arities, and their tests are re-encoded into the APPS form ``prime_code`` reads.

    python -m scout.data.train_code --out-dir DIR
"""

import glob
import json
import os
import random

import pandas as pd
from huggingface_hub import snapshot_download

from .common import out_dir_arg, row, save, starter_prompt, stdin_prompt

REPO = "agentica-org/DeepCoder-Preview-Dataset"
REVISION = "177913a7bd43791646ef6a43645caa3c871ab3db"


def signature(fn_name: str, arities: set[int]) -> str:
    """``def f(arg1, arg2, arg3=None):`` admitting every arity seen in the tests (calls are positional)."""
    names = [f"arg{i + 1}" for i in range(max(arities))]
    lo = min(arities)
    return f"def {fn_name}({', '.join(names[:lo] + [f'{n}=None' for n in names[lo:]])}):"


def apps_tests(t: dict) -> dict:
    """TACO call-based tests (argument lists, singleton-wrapped outputs) -> one JSON value per line (APPS)."""
    return {
        "fn_name": t["fn_name"],
        "inputs": ["\n".join(json.dumps(a) for a in args) for args in t["inputs"]],
        "outputs": [json.dumps(o[0] if isinstance(o, list) and len(o) == 1 else o) for o in t["outputs"]],
    }


def build() -> list[dict]:
    root = snapshot_download(REPO, repo_type="dataset", revision=REVISION, allow_patterns="taco/*")
    files = sorted(glob.glob(os.path.join(root, "taco", "train-*.parquet")))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    rows = []
    for i, r in df.iterrows():
        tests = r["tests"] if isinstance(r["tests"], str) else json.dumps(r["tests"])
        try:
            t = json.loads(tests)
        except json.JSONDecodeError:
            continue
        if not (isinstance(t, dict) and t.get("inputs") and t.get("outputs")):
            continue
        if t.get("fn_name"):
            arities = {len(a) for a in t["inputs"] if isinstance(a, list)}
            if not arities:
                continue
            content = starter_prompt(str(r["problem"]), signature(t["fn_name"], arities))
            gt, shape = json.dumps(apps_tests(t)), "starter"
        else:
            content, gt, shape = stdin_prompt(str(r["problem"])), tests, "stdin"
        rows.append(row("taco", "code", content, gt, split="train", index=int(i), shape=shape))
    return rows


if __name__ == "__main__":
    out_dir = out_dir_arg(__doc__)
    rows = build()
    save(rows, out_dir, "taco")
    save(random.Random(0).sample(rows, 128), out_dir, "taco_val")
