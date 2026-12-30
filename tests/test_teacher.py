# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""CPU tests of the teacher's data plumbing, with its worker calls replaced by scripted fakes."""

from types import SimpleNamespace

import numpy as np
import torch

from scout.config import ScoutConfig
from scout.teacher import REWARD_KEYS, Teacher, row_tokens, sequence_batch
from verl import DataProto
from verl.experimental.teacher_loop.teacher_manager import _move_response_rows
from verl.workers.utils.padding import left_right_2_no_padding, no_padding_2_padding

PAD = 0
PROMPTS = [[11, 12, 13], [21, 22]]
RESPONSES = [[101, 102, 103, 104], [201, 202]]


def student_batch():
    """A student rollout batch in verl's padded layout, responses padded beyond their longest row."""
    batch = sequence_batch(PROMPTS, RESPONSES, PAD)
    zeros = torch.zeros(len(PROMPTS), 2, dtype=torch.long)
    for key in ("responses", "input_ids", "attention_mask", "position_ids", "response_mask"):
        batch.batch[key] = torch.cat([batch.batch[key], zeros], dim=1)
    batch.non_tensor_batch["uid"] = np.array(["a", "b"], dtype=object)
    for key in ("data_source", "reward_model", "extra_info"):
        batch.non_tensor_batch[key] = np.array([{}, {}], dtype=object)
    return batch


def fake_teacher():
    """A Teacher whose worker calls are scripted: log-prob of a token == the token id."""
    teacher = Teacher.__new__(Teacher)
    teacher.scout = ScoutConfig(rollout_n=2)
    teacher.use_ref = True
    teacher.pad_id = PAD
    teacher._forward = lambda method, data: data.batch["responses"].float() * data.batch["response_mask"]
    return teacher


def test_row_tokens_round_trip():
    prompts, responses = row_tokens(student_batch())
    assert prompts == PROMPTS and responses == RESPONSES


def test_teacher_log_probs_align_with_student_tokens():
    """What the distillation loss reads back at response position r must be the teacher's score of token r."""
    batch = student_batch()
    for teacher_prompts in (PROMPTS, [[7], [7]], [[7] * 9, [8] * 5]):  # same, shorter and longer than the student's
        full, ids = fake_teacher().log_probs(batch, teacher_prompts)
        td = batch.to_tensordict()
        td["teacher_logprobs"], td["teacher_ids"] = full, ids
        td = left_right_2_no_padding(td)
        read_back = no_padding_2_padding(td["teacher_logprobs"], td)
        expected = (batch.batch["responses"] * batch.batch["response_mask"]).float()
        assert torch.equal(read_back, expected), teacher_prompts


def test_grpo_update_rolls_out_from_teacher_prompt_plus_prefix():
    batch = student_batch()
    teacher = fake_teacher()
    seen = {}

    def generate(contexts):
        seen["contexts"] = contexts
        return [[900 + i] for i in range(len(contexts) * teacher.scout.rollout_n)]

    def score(prompts, answers, info):
        seen["answers"], seen["uids"] = answers, list(info["uid"])
        return torch.tensor([float(i % 2) for i in range(len(answers))])

    def update(data):
        seen["update"] = data
        return {"actor/pg_loss": 0.0}

    teacher._generate, teacher._score, teacher._update = generate, score, update
    teacher_prompts = [[7, 7], [8]]
    metrics = teacher.grpo_update(batch, np.array([2, 2]), teacher_prompts)

    # Row 1 has a 2-token response, so a 2-token prefix leaves no continuation: only row 0 is rolled out.
    assert seen["contexts"] == [[7, 7, 101, 102]]
    assert seen["answers"] == [[101, 102, 900], [101, 102, 901]]
    assert seen["uids"] == ["a", "a"]
    advantages = seen["update"].batch["advantages"]
    assert advantages[0, 0] < 0 < advantages[1, 0]
    assert metrics["scout/teacher_rows"] == 1.0


def test_grpo_update_skips_when_no_row_has_a_continuation():
    teacher = fake_teacher()
    assert teacher.grpo_update(student_batch(), np.array([4, 2]), PROMPTS) == {"scout/teacher_rows": 0.0}


def test_score_grades_prefix_plus_continuation_across_reward_workers():
    graded = {}

    def compute_reward(data: DataProto):
        graded["responses"], graded["n"] = row_tokens(data)[1], len(data)
        return SimpleNamespace(batch={"rm_scores": data.batch["response_mask"].float()})  # reward = length

    teacher = fake_teacher()
    teacher.trainer = SimpleNamespace(
        reward_loop_manager=SimpleNamespace(reward_loop_workers=[None] * 4), _compute_reward_colocate=compute_reward
    )
    info = {k: [None] * 3 for k in REWARD_KEYS}
    scores = teacher._score([[1], [2], [3]], [[5, 6], [5], [5, 6, 7]], info)
    assert graded["n"] == 4  # padded to a multiple of the reward workers
    assert graded["responses"][:3] == [[5, 6], [5], [5, 6, 7]]
    assert scores.tolist() == [2.0, 1.0, 3.0]


def test_frozen_teacher_rows_move_to_the_student_prompt_length():
    # The OPD baseline's vLLM teacher scores [its own prompt] + [response]; row j holds the log-prob of token j + 1.
    response, student_prompt = [7, 8, 9], [1, 2, 3, 4]

    def score(prompt):  # stand-in teacher: the log-prob of token t is -t
        ids = torch.tensor(prompt[1:] + response + [0]).unsqueeze(-1)
        return ids, -ids.float()

    shared_ids, shared_logprobs = score(student_prompt)
    rows = slice(len(student_prompt) - 1, len(student_prompt) - 1 + len(response))
    for teacher_prompt in ([5, 6], [5, 6, 7, 8, 9, 10]):
        ids, logprobs = _move_response_rows(
            *score(teacher_prompt), len(teacher_prompt), len(student_prompt), len(response), pad_token_id=PAD
        )
        assert ids.shape == shared_ids.shape and logprobs.shape == shared_logprobs.shape
        assert torch.equal(ids[rows], shared_ids[rows]) and torch.equal(logprobs[rows], shared_logprobs[rows])
