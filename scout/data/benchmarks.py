# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Evaluation sets: six math benchmarks and LiveCodeBench v5 / HumanEval(+) / MBPP, one ``<name>.parquet`` each.

Integer answers are normalised ("070" becomes "70"). HumanEval rows carry both the original and the HumanEval+ test
suites; LiveCodeBench rows carry only the ``question_id``, and its tests are loaded at grading time.

    python -m scout.data.benchmarks --out-dir DIR
"""

import json
import re
from functools import partial

from datasets import load_dataset
from huggingface_hub import hf_hub_download

from .common import math_prompt, mbpp_prompt, out_dir_arg, row, save, starter_prompt, stdin_prompt

MATH_SOURCE = "DigitalLearningGmbH/MATH-lighteval"
COMPETITIONS = {  # name: (dataset, split, question field, answer field)
    "aime2024": ("Maxwell-Jia/AIME_2024", "train", "Problem", "Answer"),
    "aime2025": ("yentinglin/aime_2025", "train", "problem", "answer"),
    "amc23": ("math-ai/amc23", "test", "question", "answer"),
    "hmmt": ("MathArena/hmmt_feb_2025", "train", "problem", "answer"),
}
LCB_V5_FILES = ("test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl", "test5.jsonl")
REVISIONS = {  # the Hub revisions the parquets were checked against, row for row
    "Maxwell-Jia/AIME_2024": "8d88b2876a82a080e2f172cc9b25d0d9d2cb4792",
    "yentinglin/aime_2025": "6f71d77b0b89b9dabe07ab466c51df33f514df7f",
    "math-ai/amc23": "80815d37005feb82cd7f8fbc6901d5d3eff43057",
    "MathArena/hmmt_feb_2025": "6fdc4277120810ff75aa22d2d5489b91f7a262a1",
    "Hothan/OlympiadBench": "91184b52131e7fc9455fef848035173aea8cc01a",
    "HuggingFaceH4/MATH-500": "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
    "livecodebench/code_generation_lite": "0fe84c3912ea0c4d4a78037083943e8f0c4dd505",
    "openai_humaneval": "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544",
    "evalplus/humanevalplus": "d32357cf319e50e9c8d8dab5ea876c72b0fd321b",
    "mbpp": "4bb6404fdc6cacfda99d4ac4205087b89d32030c",
}


def load(dataset: str, *args, **kwargs):
    return load_dataset(dataset, *args, revision=REVISIONS[dataset], **kwargs)


def norm(answer) -> str:
    """Integer numerals as plain integers ("070" and "27.0" become "70" and "27"); other answers unchanged."""
    s = str(answer).strip()
    return str(int(s.split(".")[0])) if re.fullmatch(r"[+-]?\d+(\.0*)?", s) else s


def competition(name: str) -> list[dict]:
    dataset, split, question, answer = COMPETITIONS[name]
    return [
        row(MATH_SOURCE, "math", math_prompt(r[question]), norm(r[answer]), split=name, index=i)
        for i, r in enumerate(load(dataset, split=split))
    ]


def olympiadbench():
    # This config is text-only; keeping single-answer problems leaves 581 of 674.
    ds = load("Hothan/OlympiadBench", "OE_TO_maths_en_COMP", split="train")
    return [
        row(MATH_SOURCE, "math", math_prompt(r["question"]), norm(r["final_answer"][0]), split="olympiadbench", index=i)
        for i, r in enumerate(ds)
        if not r["is_multiple_answer"]
    ]


def math500():
    ds = load("HuggingFaceH4/MATH-500", split="test")
    return [
        row(
            "HuggingFaceH4/MATH-500",
            "math",
            math_prompt(r["problem"]),
            str(r["answer"]),
            split="math500",
            index=i,
            level=r["level"],
        )
        for i, r in enumerate(ds)
    ]


def lcb_v5_problems():
    """Raw LiveCodeBench ``release_v5`` records (880 problems), in release order."""
    for name in LCB_V5_FILES:
        repo = "livecodebench/code_generation_lite"
        with open(hf_hub_download(repo, name, repo_type="dataset", revision=REVISIONS[repo])) as f:
            yield from (json.loads(line) for line in f if line.strip())


def lcb_v5():
    rows = []
    for i, p in enumerate(lcb_v5_problems()):
        q, starter = p["question_content"], (p["starter_code"] or "").strip()
        content = starter_prompt(q, starter) if starter else stdin_prompt(q)
        rows.append(
            row(
                "livecodebench",
                "code",
                content,
                "",
                split="livecodebench",
                index=i,
                question_id=str(p["question_id"]),
                version="release_v5",
            )
        )
    return rows


def humaneval():
    orig = {r["task_id"]: r["test"] for r in load("openai_humaneval", split="test")}
    rows = []
    for i, r in enumerate(load("evalplus/humanevalplus", split="test")):
        content = starter_prompt(
            "Implement the function described by the signature and docstring below.", r["prompt"].rstrip()
        )
        gt = json.dumps({"entry_point": r["entry_point"], "test_plus": r["test"], "test_orig": orig[r["task_id"]]})
        rows.append(row("humaneval", "code", content, gt, split="humaneval", index=i, task_id=r["task_id"]))
    return rows


def mbpp():
    rows = []
    for i, r in enumerate(load("mbpp", "full", split="test")):
        content = mbpp_prompt(r["text"], "\n".join(r["test_list"]))
        gt = json.dumps({"tests": r["test_list"], "setup": r["test_setup_code"]})
        rows.append(row("mbpp", "code", content, gt, split="mbpp", index=i, task_id=r["task_id"]))
    return rows


BENCHMARKS = {
    **{name: partial(competition, name) for name in COMPETITIONS},
    "olympiadbench": olympiadbench,
    "math500": math500,
    "lcb_v5": lcb_v5,
    "humaneval": humaneval,
    "mbpp": mbpp,
}


if __name__ == "__main__":
    out_dir = out_dir_arg(__doc__)
    for name, build in BENCHMARKS.items():
        save(build(), out_dir, name)
