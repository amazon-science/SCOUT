# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

import numpy as np

from scout.prefix import prefix_lengths


def test_linear_ramp():
    n = np.array([100, 100, 100])
    assert prefix_lengths(n, 0, 10).tolist() == [1, 1, 1]  # at least one student token
    assert prefix_lengths(n, 5, 10).tolist() == [50, 50, 50]
    assert prefix_lengths(n, 10, 10).tolist() == [100, 100, 100]  # fully consumed: no continuation
    assert prefix_lengths(n, 20, 10).tolist() == [100, 100, 100]


def test_edge_lengths_and_rounding():
    assert prefix_lengths(np.array([0, 1, 3]), 5, 10).tolist() == [0, 1, 2]  # round half to even: 1.5 -> 2
    assert prefix_lengths(np.array([5]), 1, 10).tolist() == [1]  # 0.5 -> 0, floored to 1


def test_rollout_from_prompt():
    assert prefix_lengths(np.array([7, 0, 30]), 3, 10, from_prompt=True).tolist() == [0, 0, 0]
