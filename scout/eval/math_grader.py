# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Math answer grading used for every math benchmark in the paper.

A response is correct if any of three graders accepts it, tried in order: EvalScope answer extraction and
equivalence (also handles answers without ``\\boxed{}``), verl's strict MATH boxed-answer grader, and Math-Verify on
the last ``\\boxed{}``.
"""

import signal

from math_verify import parse, verify

from verl.utils.reward_score import math_reward

from .evalscope_math_parser import extract_answer, math_equal

EVALSCOPE_TIMEOUT_S = 8


class _Timeout(BaseException):
    # A BaseException, because math_equal swallows every Exception and would otherwise keep simplifying.
    pass


def _raise_timeout(signum, frame):
    raise _Timeout


def last_boxed(text: str) -> str | None:
    """Brace-balanced content of the last ``\\boxed{...}``, or None."""
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    depth, i = 1, start + len("\\boxed{")
    for j in range(i, len(text)):
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        if depth == 0:
            return text[i:j]
    return None


def evalscope_correct(text: str, gt: str) -> bool:
    """EvalScope extraction + ``math_equal``; pathological inputs time out (main thread only) and count as wrong."""
    previous = signal.signal(signal.SIGALRM, _raise_timeout)
    try:
        signal.alarm(EVALSCOPE_TIMEOUT_S)
        return bool(math_equal(extract_answer(text), str(gt)))
    except (_Timeout, Exception):
        return False
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def strict_correct(text: str, gt: str) -> bool:
    return math_reward.compute_score(text, gt) > 0.5


def math_verify_correct(text: str, gt: str) -> bool:
    """Math-Verify on the last boxed answer; the reference is wrapped in ``$`` so it parses as LaTeX."""
    boxed = last_boxed(text)
    if boxed is None:
        return False
    gt = str(gt).strip()
    if not (gt.startswith("$") or "\\boxed" in gt):
        gt = f"${gt}$"
    try:
        return bool(verify(parse(gt), parse("\\boxed{" + boxed + "}")))
    except Exception:
        return False


def grade_math(text: str, gt: str) -> bool:
    return evalscope_correct(text, gt) or strict_correct(text, gt) or math_verify_correct(text, gt)
