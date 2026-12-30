# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

import numpy as np
import pytest
from transformers import AutoTokenizer

from scout.eval.continuation import accuracy, truncate


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")


def test_truncate_keeps_a_token_prefix(tokenizer):
    text = "We compute 2 + 3 = 5, so the answer is \\boxed{5}."
    n = len(tokenizer.encode(text, add_special_tokens=False))
    prefix, kept, total = truncate(text, tokenizer, 0.5)
    assert (kept, total) == (n // 2, n)
    assert text.startswith(prefix) and 0 < len(prefix) < len(text)
    assert truncate(text, tokenizer, 0.01)[1] == 1  # at least one student token


def test_accuracy_weights_rows_and_resamples_problems():
    rows = [{"index": 0, "correct": c} for c in (True, True, False, False)] + [{"index": 1, "correct": True}] * 4
    acc, sem = accuracy(rows)
    assert acc == 0.75
    assert sem == pytest.approx(np.std([0.5, 1.0], ddof=1) / np.sqrt(2))
