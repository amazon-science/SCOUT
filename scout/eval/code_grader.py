# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Code grading: HumanEval / HumanEval+ / MBPP in a subprocess harness, LiveCodeBench v5 with its official runner.

The graded program is the last ```python block of the response. LiveCodeBench needs ``lcb_runner`` from
https://github.com/LiveCodeBench/LiveCodeBench (commit 28fef95) on ``PYTHONPATH``.
"""

import json
import multiprocessing as mp
import os
import re
import subprocess
import sys
import tempfile
from collections import defaultdict

from ..data.benchmarks import lcb_v5_problems

HARNESS_TIMEOUT_S = 10
LCB_TIMEOUT_S = 6

# Imports that the HumanEval prompts provide and answers often omit; prepended to every program.
PREAMBLE = (
    "from typing import List, Dict, Tuple, Optional, Set, Any, Union, Callable, Iterable, Sequence\n"
    "import math, re, collections, itertools, functools, heapq, bisect, string\n"
)


def extract_code(text: str) -> str:
    """Last ```python block, else the last fenced block, else the text after the last ``</think>``."""
    if "```python" in text:
        return text.split("```python")[-1].split("```")[0]
    blocks = re.findall(r"```(?:\w+)?\n(.*?)```", text, flags=re.S)
    if blocks:
        return blocks[-1]
    return text.rsplit("</think>", 1)[-1]


def harness(bench: str, ground_truth: str) -> str:
    """Test code run after the candidate for ``humaneval``, ``humaneval_plus`` or ``mbpp``."""
    gt = json.loads(ground_truth)
    if bench == "mbpp":
        return (gt["setup"] or "") + "\n" + "\n".join(gt["tests"]) + "\n"
    tests = gt["test_plus"] if bench == "humaneval_plus" else gt["test_orig"]
    return tests + f"\n\ncheck({gt['entry_point']})\n"


def _passes(program: str) -> bool:
    with tempfile.TemporaryDirectory() as cwd:
        path = os.path.join(cwd, "main.py")
        with open(path, "w") as f:
            f.write(program)
        try:
            proc = subprocess.run(
                [sys.executable, path],
                cwd=cwd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=HARNESS_TIMEOUT_S,
            )
        except subprocess.TimeoutExpired:
            return False
    return proc.returncode == 0


def grade_programs(bench: str, samples: list[tuple[str, str]], workers: int = 48) -> list[bool]:
    """Pass/fail of each (response, ground truth) pair: the program must exit 0 under the harness."""
    programs = [PREAMBLE + extract_code(text) + "\n\n" + harness(bench, gt) for text, gt in samples]
    with mp.Pool(workers) as pool:
        return pool.map(_passes, programs)


def grade_lcb(samples: list[tuple[str, str]], workers: int = 48) -> list[bool]:
    """Pass/fail of each (question_id, response) pair on the public and private LiveCodeBench tests."""
    from lcb_runner.benchmarks.code_generation import CodeGenerationProblem
    from lcb_runner.evaluation.compute_code_generation_metrics import codegen_metrics
    from lcb_runner.lm_styles import LMStyle
    from lcb_runner.utils.extraction_utils import extract_code as lcb_extract_code

    def extract(text: str) -> str:
        return extract_code(text) if "```python" in text else lcb_extract_code(text, LMStyle.OpenAIChat)

    problems = {str(p["question_id"]): p for p in lcb_v5_problems()}
    groups = defaultdict(list)
    for k, (qid, _) in enumerate(samples):
        groups[qid].append(k)
    _, results, _ = codegen_metrics(
        [CodeGenerationProblem(**problems[qid]).get_evaluation_sample() for qid in groups],
        [[extract(samples[k][1]) for k in ks] for ks in groups.values()],
        k_list=[1],
        num_process_evaluate=workers,
        timeout=LCB_TIMEOUT_S,
        debug=False,
    )
    passed = [False] * len(samples)
    for i, ks in enumerate(groups.values()):
        for k, tests in zip(ks, results[i], strict=True):
            passed[k] = len(tests) > 0 and all(t > 0 for t in tests)
    return passed
