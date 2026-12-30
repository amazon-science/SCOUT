# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Verifiable reward for the teacher's GRPO update (``custom_reward_function``).

Math: Math-Verify on the full response against the reference answer (1 or 0). Code: verl's ``prime_code`` sandbox
on the dataset's test cases: 1 if every test passes, else the fraction of the first 10 tests passed.
"""

from verl.utils.reward_score import default_compute_score, math_verify

# The data sources scout.data emits for training and in-training validation; add yours here.
MATH_DATA_SOURCES = ("openr1_math", "DigitalLearningGmbH/MATH-lighteval", "HuggingFaceH4/MATH-500")
CODE_DATA_SOURCES = ("taco", "apps", "codecontests", "codeforces")


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    if data_source in MATH_DATA_SOURCES:
        return math_verify.compute_score(solution_str, ground_truth)
    if data_source in CODE_DATA_SOURCES:
        return default_compute_score(data_source, solution_str, ground_truth, extra_info)
    raise ValueError(
        f"scout/reward.py has no reward for data_source={data_source!r}; add it there "
        "(the code benchmarks are graded by scout.eval, not during training)"
    )
