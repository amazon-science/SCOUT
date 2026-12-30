# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""The ``scout`` config block: how the teacher is trained.

The teacher model is ``distillation.teacher_models.teacher_model.model_path``, served with that block's
``inference.tensor_model_parallel_size`` and ``inference.gpu_memory_utilization``; everything else (FSDP, sequence
parallelism, token budgets, sampling) is copied from the student's ``actor_rollout_ref``. The student's objective is
``distillation.distillation_loss``.
"""

from dataclasses import dataclass
from typing import Optional

from verl.base_config import BaseConfig


@dataclass
class ScoutConfig(BaseConfig):
    """Teacher-side SCOUT hyperparameters.

    Args:
        teacher_lr: Teacher learning rate (paper Table 8).
        update_interval: ``f``: the teacher is updated on global steps 1, 1+f, 1+2f, ... (paper: 10).
        rollout_n: GRPO group size ``K``: continuations sampled per student prefix (paper: 8).
        kl_coef: Weight of the KL(teacher || initial teacher) loss; 0 disables it (paper: 0.001).
        kl_loss_type: KL estimator passed to ``verl.trainer.ppo.core_algos.kl_penalty``.
        norm_adv_by_std: GRPO advantage normalisation by the group std. ``False`` together with
            ``loss_agg_mode="seq-mean-token-sum-norm"`` is Dr. GRPO.
        loss_agg_mode: Teacher loss aggregation; ``None`` inherits ``actor_rollout_ref.actor.loss_agg_mode``.
        rollout_from_prompt: Start teacher rollouts from the prompt instead of a student prefix: the
            "OPD + Teacher GRPO" control of paper Table 4.

    Whether the teacher scores and continues student responses after the prompt in its own chat template is
    ``distillation.teacher_own_chat_template`` (see ``scout.teacher_prompt``).
    """

    teacher_lr: float = 5e-6
    update_interval: int = 10
    rollout_n: int = 8
    kl_coef: float = 0.001
    kl_loss_type: str = "low_var_kl"
    norm_adv_by_std: bool = True
    loss_agg_mode: Optional[str] = None
    rollout_from_prompt: bool = False

    def __post_init__(self):
        if self.update_interval < 1:
            raise ValueError(f"scout.update_interval must be >= 1, got {self.update_interval}")
        if self.rollout_n < 2:
            raise ValueError(f"scout.rollout_n must be >= 2 for a GRPO group, got {self.rollout_n}")
        if self.kl_coef < 0:
            raise ValueError(f"scout.kl_coef must be >= 0, got {self.kl_coef}")
