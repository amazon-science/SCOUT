# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Prompt templates and the verl parquet row schema shared by the data builders.

Math prompts append a step-by-step boxed-answer instruction to the problem. Code prompts use the LiveCodeBench
wrapper, in its stdin or starter-code variant, for training and evaluation alike.
"""

import argparse
import os

import pandas as pd

MATH_INSTRUCTION = "Let's think step by step and output the final answer within \\boxed{}."

CODE_INSTRUCTION = (
    "You will be given a question (problem specification) and will generate a correct Python program that "
    "matches the specification and passes all tests.\n\n"
)
STDIN_FORMAT = (
    "Read the inputs from stdin solve the problem and write the answer to stdout (do not directly test on "
    "the sample inputs). Enclose your code within delimiters as follows. Ensure that when the python "
    "program runs, it reads the inputs, runs the algorithm and writes output to STDOUT.\n"
    "```python\n# YOUR CODE HERE\n```\n\n"
)
STARTER_FORMAT = (
    "You will use the following starter code to write the solution to the problem and enclose your code "
    "within delimiters.\n"
)


def math_prompt(problem: str) -> str:
    return f"{problem} {MATH_INSTRUCTION}"


def stdin_prompt(question: str) -> str:
    return f"{CODE_INSTRUCTION}Question: {question}\n\n{STDIN_FORMAT}"


def starter_prompt(question: str, starter: str) -> str:
    return f"{CODE_INSTRUCTION}Question: {question}\n\n{STARTER_FORMAT}```python\n{starter}\n```\n\n"


def mbpp_prompt(task: str, tests: str) -> str:
    return (
        f"{CODE_INSTRUCTION}Question: {task}\n\n"
        "Write a Python function that satisfies the task above. Your program must pass these tests:\n"
        f"```python\n{tests}\n```\n\n"
        "Enclose your code within delimiters as follows.\n"
        "```python\n# YOUR CODE HERE\n```\n\n"
    )


def row(data_source: str, ability: str, content: str, ground_truth: str, **extra_info) -> dict:
    """One verl dataset row with a single user turn."""
    return {
        "data_source": data_source,
        "prompt": [{"role": "user", "content": content}],
        "ability": ability,
        "reward_model": {"style": "rule", "ground_truth": ground_truth},
        "extra_info": extra_info,
    }


def save(rows: list[dict], out_dir: str, name: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{name}.parquet")
    pd.DataFrame(rows).to_parquet(path, index=False)
    print(f"{name}: {len(rows)} rows -> {path}")


def out_dir_arg(description: str) -> str:
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", required=True)
    return parser.parse_args().out_dir
