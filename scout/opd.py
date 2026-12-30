# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""OPD baseline of the paper (Tables 1-3), as run in the README:

    ENTRY=scout.opd bash scripts/train.sh --config-name <recipe> distillation.nnodes=1 trainer.balance_batch=true ...

verl's on-policy distillation with a SCOUT recipe's student settings: a frozen teacher served by vLLM scores each
student response (prompt log-probs), and the ``scout`` block is unused.
"""

import hydra
from omegaconf import open_dict

from verl.trainer.main_ppo import run_ppo
from verl.utils import hf_tokenizer
from verl.utils.device import auto_set_device

from .main import resolve_data_paths, resolve_reward
from .teacher_prompt import check_chat_templates, check_shared_vocab, check_teacher_path


def opd_config(config):
    """A SCOUT recipe's config, ready for verl's OPD trainer."""
    config = resolve_data_paths(resolve_reward(config))
    with open_dict(config):
        inference = config.distillation.teacher_models.teacher_model.inference
        # vLLM prompt log-probs are at temperature 1; the Skywork recipe's rollouts sample at 0.6.
        inference.temperature = 1.0
        # The student's context, not the teacher model's full one (whose KV cache would not fit).
        if inference.max_model_len is None:
            inference.max_model_len = config.actor_rollout_ref.rollout.max_model_len
        # Its own checkpoint directory: auto-resume must not pick up a SCOUT run of the same recipe.
        if not config.trainer.experiment_name.endswith("_opd"):
            config.trainer.experiment_name += "_opd"
    return config


@hydra.main(config_path="config", config_name="qwen3_4b_to_qwen3_1.7b_math", version_base=None)
def main(config):
    auto_set_device(config)
    config = opd_config(config)
    check_teacher_path(config)
    teacher = config.distillation.teacher_models.teacher_model
    trust_remote_code = config.data.get("trust_remote_code", False)
    student_tokenizer = hf_tokenizer(config.actor_rollout_ref.model.path, trust_remote_code=trust_remote_code)
    teacher_tokenizer = hf_tokenizer(teacher.model_path, trust_remote_code=trust_remote_code)
    check_shared_vocab(student_tokenizer, teacher_tokenizer)
    if config.distillation.teacher_own_chat_template:
        check_chat_templates(student_tokenizer, teacher_tokenizer, config.data.apply_chat_template_kwargs)
    run_ppo(config)


if __name__ == "__main__":
    main()
