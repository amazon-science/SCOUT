# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Student-prefix schedule (paper Sec. 3.2 and Fig. 2)."""

import numpy as np


def prefix_lengths(response_lengths, step: int, total_steps: int, from_prompt: bool = False) -> np.ndarray:
    """Split point ``L_t`` of each student response at 0-indexed training ``step`` of ``total_steps``.

    The prefix ratio grows linearly from 0 to 1 over training, ``L_t = clamp(round(t / S * N), 1, N)``: at least
    one student token is kept, and a response is fully consumed (no teacher continuation) only at the very end.
    ``from_prompt`` gives ``L_t = 0`` for every row, i.e. the teacher rolls out from the prompt alone.
    """
    n = np.asarray(response_lengths, dtype=np.int64)
    if from_prompt:
        return np.zeros_like(n)
    ratio = min(1.0, step / total_steps)
    return np.clip(np.rint(ratio * n).astype(np.int64), np.minimum(1, n), n)
