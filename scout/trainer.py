# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""SCOUT training loop (paper Sec. 3.2, Fig. 2).

Each step:
  1. the student samples one response per prompt;
  2. every ``scout.update_interval`` steps, the teacher is updated with GRPO on continuations of student prefixes
     whose length grows linearly over training;
  3. the student takes an on-policy distillation step on its full response, supervised by the (updated) teacher;
  4. the student's new weights are pushed to its vLLM engine.
"""

import os
import uuid

import numpy as np
import torch
from omegaconf import OmegaConf

from verl import DataProto
from verl.trainer.distillation.losses import get_distillation_loss_settings
from verl.trainer.ppo.ray_trainer import RayPPOTrainer, compute_response_mask
from verl.trainer.ppo.utils import need_critic
from verl.utils import hf_tokenizer
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.metric import reduce_metrics
from verl.utils.tracking import Tracking

from .config import ScoutConfig
from .prefix import prefix_lengths
from .teacher import Teacher
from .teacher_prompt import check_chat_templates, check_shared_vocab, check_teacher_path, render_prompt_ids


def check_config(config):
    """Reject settings the SCOUT loop does not support, before Ray starts."""
    if "scout" not in config:
        raise ValueError("not a SCOUT recipe (no `scout` block): run verl GRPO recipes with ENTRY=scout.grpo")
    check_teacher_path(config)
    rollout = config.actor_rollout_ref.rollout
    if rollout.name != "vllm":
        raise ValueError("SCOUT serves the student and teacher with vLLM: set actor_rollout_ref.rollout.name=vllm")
    if rollout.n != 1:
        raise ValueError("SCOUT distills one student response per prompt: set actor_rollout_ref.rollout.n=1")
    if config.trainer.balance_batch:
        raise ValueError("trainer.balance_batch is not supported by the SCOUT loop; set it to false")
    loss = config.distillation.distillation_loss
    if not config.distillation.enabled or loss.use_task_rewards or not loss.use_policy_gradient:
        raise ValueError(
            "SCOUT's student objective is on-policy distillation: set distillation.enabled=true, "
            "distillation.distillation_loss.use_task_rewards=false and use_policy_gradient=true"
        )
    if get_distillation_loss_settings(loss.loss_mode).use_topk:
        raise ValueError(f"loss_mode={loss.loss_mode} needs top-k teacher log-probs; SCOUT scores sampled tokens only")
    if need_critic(config):
        raise ValueError("SCOUT trains no critic: use algorithm.adv_estimator=grpo")
    if OmegaConf.select(config, "reward.sandbox_fusion.url"):
        raise ValueError("reward.sandbox_fusion is not used: SCOUT grades code with scout/reward.py")


class ScoutTrainer(RayPPOTrainer):
    """Co-trains a student (``global_pool``) and a trainable teacher (``teacher_pool``)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.scout_config = omega_conf_to_dataclass(self.config.scout, dataclass_type=ScoutConfig)
        cfg = self.config
        available = len(self.train_dataloader) * cfg.trainer.total_epochs
        if self.total_training_steps > available:
            raise ValueError(
                f"trainer.total_training_steps={self.total_training_steps} exceeds the {available} batches"
            )
        teacher_path = cfg.distillation.teacher_models.teacher_model.model_path
        self.teacher_tokenizer = hf_tokenizer(teacher_path, trust_remote_code=cfg.data.get("trust_remote_code", False))
        check_shared_vocab(self.tokenizer, self.teacher_tokenizer)
        if cfg.distillation.teacher_own_chat_template:
            kwargs = cfg.data.apply_chat_template_kwargs
            check_chat_templates(self.tokenizer, self.teacher_tokenizer, kwargs)
            for dataset in (self.train_dataset, self.val_dataset):
                prompts = dataset.dataframe[dataset.prompt_key]
                longest = max(len(render_prompt_ids(self.teacher_tokenizer, p, kwargs)) for p in prompts)
                if longest > cfg.data.max_prompt_length:
                    raise ValueError(f"a teacher-rendered prompt has {longest} tokens > data.max_prompt_length")
        # Teacher log-probs come from the trainable teacher, not from a frozen inference teacher: with no teacher
        # client, verl's rollout skips its own teacher queries while the student keeps the distillation loss.
        self.use_teacher_policy = False

    def init_workers(self):
        super().init_workers()
        self.distillation_config = omega_conf_to_dataclass(self.config.distillation)
        self.teacher = Teacher(self)

    # ------------------------------------------------------------------ checkpoints
    def _save_checkpoint(self):
        # The teacher is saved first: the student's save marks the step as the one to resume from.
        trainer = self.config.trainer
        step_dir = f"global_step_{self.global_steps}"
        hdfs = trainer.default_hdfs_dir
        self.teacher.wg.save_checkpoint(
            os.path.join(trainer.default_local_dir, step_dir, "teacher"),
            None if hdfs is None else os.path.join(hdfs, step_dir, "teacher"),
            self.global_steps,
            max_ckpt_to_keep=trainer.max_actor_ckpt_to_keep,
        )
        super()._save_checkpoint()

    def _load_checkpoint(self):
        super()._load_checkpoint()
        if self.global_steps == 0:
            return
        # Resume the teacher from the checkpoint the student was resumed from.
        trainer = self.config.trainer
        if trainer.resume_mode == "resume_path":
            step_dir = trainer.resume_from_path
        else:
            step_dir = os.path.join(trainer.default_local_dir, f"global_step_{self.global_steps}")
        path = os.path.abspath(os.path.join(step_dir, "teacher"))
        if not os.path.isdir(path):
            raise FileNotFoundError(f"student resumed from step {self.global_steps} but there is no teacher at {path}")
        self.teacher.wg.load_checkpoint(path, del_local_after_load=trainer.del_local_ckpt_after_load)

    # ------------------------------------------------------------------ training loop
    def fit(self):
        cfg = self.config
        scout = self.scout_config
        tracking = Tracking(
            project_name=cfg.trainer.project_name,
            experiment_name=cfg.trainer.experiment_name,
            default_backend=cfg.trainer.logger,
            config=OmegaConf.to_container(cfg, resolve=True),
        )
        self.global_steps = 0
        self._load_checkpoint()
        # The student's vLLM engine starts with dummy weights.
        self.checkpoint_manager.update_weights(self.global_steps)
        if cfg.trainer.val_before_train or cfg.trainer.val_only:
            tracking.log(data=self._validate(), step=self.global_steps)
            if cfg.trainer.val_only:
                return

        self.global_steps += 1
        start_epoch = (self.global_steps - 1) // len(self.train_dataloader)
        for epoch in range(start_epoch, cfg.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                t = self.global_steps - 1  # 0-indexed step, drives the prefix schedule and the teacher cadence
                is_last_step = self.global_steps >= self.total_training_steps
                metrics = {"training/epoch": epoch}

                # 1. student rollout
                batch = DataProto.from_single_dict(batch_dict)
                batch.meta_info["temperature"] = cfg.actor_rollout_ref.rollout.temperature
                batch.non_tensor_batch["uid"] = np.array([str(uuid.uuid4()) for _ in range(len(batch))], dtype=object)
                gen_batch = self._get_gen_batch(batch)
                gen_batch.meta_info["global_steps"] = self.global_steps
                gen_output = self.async_rollout_manager.generate_sequences(gen_batch)
                self.checkpoint_manager.sleep_replicas()
                gen_output.meta_info.pop("timing", None)
                batch = batch.union(gen_output)
                if "response_mask" not in batch.batch.keys():
                    batch.batch["response_mask"] = compute_response_mask(batch)
                batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()
                response_lens = batch.batch["response_mask"].sum(dim=-1)
                metrics["scout/student_response_len_mean"] = response_lens.float().mean().item()
                teacher_prompts = self.teacher.render_prompts(batch)

                # 2. teacher GRPO on continuations of student prefixes
                if t % scout.update_interval == 0:
                    lt = prefix_lengths(response_lens.numpy(), t, self.total_training_steps, scout.rollout_from_prompt)
                    metrics["scout/prefix_ratio"] = float((lt / response_lens.clamp(min=1).numpy()).mean())
                    metrics.update(self.teacher.grpo_update(batch, lt, teacher_prompts))

                # 3. student on-policy distillation on the full response
                old_log_prob, _ = self._compute_old_log_prob(batch)
                old_log_prob.batch.pop("entropys")
                batch = batch.union(old_log_prob)
                batch.batch["teacher_logprobs"], batch.batch["teacher_ids"] = self.teacher.log_probs(
                    batch, teacher_prompts
                )
                # verl's PPO plumbing expects these keys; the distillation loss computes its own advantage.
                zeros = torch.zeros_like(batch.batch["response_mask"], dtype=torch.float32)
                batch.batch["advantages"], batch.batch["token_level_rewards"] = zeros, zeros.clone()
                metrics.update(reduce_metrics(self._update_actor(batch).meta_info["metrics"]))

                # 4. sync the student's rollout engine
                self.checkpoint_manager.update_weights(self.global_steps)

                if cfg.trainer.save_freq > 0 and (is_last_step or self.global_steps % cfg.trainer.save_freq == 0):
                    self._save_checkpoint()
                if cfg.trainer.test_freq > 0 and (is_last_step or self.global_steps % cfg.trainer.test_freq == 0):
                    metrics.update(self._validate())
                tracking.log(data=metrics, step=self.global_steps)

                if is_last_step:
                    return
                self.global_steps += 1
