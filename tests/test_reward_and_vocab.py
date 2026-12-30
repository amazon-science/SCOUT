# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

import json
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf
from transformers import AutoTokenizer

from scout.reward import compute_score
from scout.teacher_prompt import check_chat_templates, check_shared_vocab, render_prompt_ids
from verl.experimental.agent_loop.agent_loop import AgentLoopWorker


def test_math_reward():
    compute_score("openr1_math", "\\boxed{1}", "1")  # start the grader's worker: a cold start can outlast its timeout
    assert compute_score("openr1_math", "so the answer is \\boxed{\\frac{1}{2}}", "0.5") == 1.0
    assert compute_score("openr1_math", "so the answer is \\boxed{3}", "0.5") == 0.0


def test_code_reward_is_the_fraction_of_tests_passed():
    tests = json.dumps({"inputs": ["1 2\n", "3 4\n"], "outputs": ["3\n", "7\n"]})
    add = "Here it is.\n```python\na, b = map(int, input().split())\nprint(a + b)\n```"
    first_only = "```python\na, b = map(int, input().split())\nprint(3)\n```"
    assert compute_score("taco", add, tests) == 1.0
    assert compute_score("taco", first_only, tests) == 0.5


class Tok:
    def __init__(self, vocab):
        self.vocab = vocab

    def get_vocab(self):
        return dict(self.vocab)

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, **kwargs):
        return {"input_ids": [len(m["content"]) for m in messages] + [kwargs.get("enable_thinking", -1)]}


def test_shared_vocab_check():
    student = Tok({"a": 0, "b": 1})
    check_shared_vocab(student, Tok({"a": 0, "b": 1, "<extra>": 2}))  # extra teacher tokens are fine
    with pytest.raises(ValueError, match="vocabulary"):
        check_shared_vocab(student, Tok({"b": 0, "a": 1}))


def test_render_prompt_ids_passes_template_kwargs():
    ids = render_prompt_ids(Tok({}), [{"role": "user", "content": "abc"}], {"enable_thinking": False})
    assert ids == [3, False]


def test_code_benchmarks_are_not_graded_by_the_training_reward():
    with pytest.raises(ValueError, match="scout.eval"):
        compute_score("mbpp", "```python\npass\n```", "{}")


def test_chat_template_check_on_real_tokenizers():
    student = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
    no_think = {"enable_thinking": False}
    check_chat_templates(student, AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507"), no_think)
    with pytest.raises(ValueError, match="generation prompt"):  # the thinking teacher's template opens <think>
        check_chat_templates(student, AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Thinking-2507"), no_think)


def test_frozen_teacher_scores_its_own_rendering_of_the_prompt():
    # The OPD baseline's agent loop, with the teacher server replaced by its config.
    no_think, teacher_path = {"enable_thinking": False}, "Qwen/Qwen3-4B-Instruct-2507"
    messages = [{"role": "user", "content": "What is 1 + 1?"}]
    student_ids = render_prompt_ids(AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B"), messages, no_think)
    worker = AgentLoopWorker.__new__(AgentLoopWorker)
    worker.config = OmegaConf.create(
        {"distillation": {"teacher_own_chat_template": True}, "data": {"apply_chat_template_kwargs": no_think}}
    )
    worker.model_config = SimpleNamespace(trust_remote_code=False)
    worker.teacher_server_manager = SimpleNamespace(
        _resolve_teacher_key=lambda key: "default",
        teacher_model_configs={"default": SimpleNamespace(model_path=teacher_path)},
    )
    worker._teacher_tokenizers = {}
    output = SimpleNamespace(multi_modal_data={}, extra_fields={"raw_prompt": messages})

    teacher_ids = worker._teacher_prompt_ids(output, student_ids, None)
    assert teacher_ids == render_prompt_ids(AutoTokenizer.from_pretrained(teacher_path), messages, no_think)
    assert len(teacher_ids) < len(student_ids)  # the student's template adds an empty thinking block
    worker.config.distillation.teacher_own_chat_template = False
    assert worker._teacher_prompt_ids(output, student_ids, None) == student_ids
