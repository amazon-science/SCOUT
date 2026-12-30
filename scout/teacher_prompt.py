# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Teacher/student tokenization contract.

The teacher scores, and continues from, the student's response token ids verbatim, so the two models must
share a vocabulary. The *prompt* is not part of the OPD objective and can be rendered with each model's own
chat template: e.g. Qwen3-1.7B renders ``enable_thinking=False`` as an empty ``<think></think>`` block that
Qwen3-4B-Instruct-2507 never produces. With ``distillation.teacher_own_chat_template=true`` the teacher sees
``[teacher-rendered prompt] + [student response ids]``; for pairs whose templates agree this is a no-op.
"""

from typing import Any

from verl.utils.chat_template import apply_chat_template
from verl.utils.tokenizer import normalize_token_ids


def check_teacher_path(config) -> None:
    """Raise unless the recipe (or the command line) names the teacher; the 8B recipe's teacher is not distributed."""
    if not config.distillation.teacher_models.teacher_model.get("model_path"):
        raise ValueError("set distillation.teacher_models.teacher_model.model_path to the teacher checkpoint")


def check_shared_vocab(student_tokenizer, teacher_tokenizer) -> None:
    """Raise unless every student token id maps to the same token string in the teacher."""
    student_vocab = student_tokenizer.get_vocab()
    teacher_vocab = teacher_tokenizer.get_vocab()
    mismatched = [tok for tok, idx in student_vocab.items() if teacher_vocab.get(tok) != idx]
    if mismatched:
        raise ValueError(
            f"SCOUT needs a teacher that shares the student's vocabulary: {len(mismatched)} of "
            f"{len(student_vocab)} student tokens map to a different id (or are missing) in the teacher, "
            f"e.g. {mismatched[:5]}. Cross-tokenizer pairs are not supported."
        )


def generation_prompt(tokenizer, chat_template_kwargs: dict | None = None) -> list[int]:
    """The tokens a chat template appends to open the assistant turn."""
    msgs, kwargs = [{"role": "user", "content": "1 + 1 = ?"}], chat_template_kwargs or {}
    turn = normalize_token_ids(apply_chat_template(tokenizer, msgs, add_generation_prompt=False, **kwargs))
    return normalize_token_ids(apply_chat_template(tokenizer, msgs, **kwargs))[len(turn) :]


def check_chat_templates(student_tokenizer, teacher_tokenizer, chat_template_kwargs: dict | None = None) -> None:
    """Raise if the teacher's generation prompt opens tokens that the student writes in its response.

    E.g. a thinking teacher whose template ends in ``<think>`` would see that tag twice before a thinking student's
    response. The teacher's generation prompt must be a prefix of the student's.
    """
    student = generation_prompt(student_tokenizer, chat_template_kwargs)
    teacher = generation_prompt(teacher_tokenizer, chat_template_kwargs)
    if student[: len(teacher)] != teacher:
        raise ValueError(
            f"the teacher's generation prompt {teacher_tokenizer.decode(teacher)!r} does not prefix the student's "
            f"{student_tokenizer.decode(student)!r}; use distillation.teacher_own_chat_template=false for this pair"
        )


def render_prompt_ids(tokenizer, messages: Any, chat_template_kwargs: dict | None = None) -> list[int]:
    """Token ids of ``messages`` under ``tokenizer``'s chat template, with the generation prompt appended."""
    return normalize_token_ids(apply_chat_template(tokenizer, list(messages), **(chat_template_kwargs or {})))
