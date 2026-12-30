# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""The trainable teacher (paper Sec. 3.2).

The teacher is a second verl hybrid engine on its own resource pool: an FSDP actor that trains, a vLLM engine that
generates continuations, and, when ``scout.kl_coef > 0``, a frozen copy of the initial teacher for the KL term. Its
vLLM engine is asleep except while generating, so it never holds GPU memory during a teacher forward or update.
"""

import asyncio
import math
from copy import deepcopy
from uuid import uuid4

import numpy as np
import ray
import torch
from omegaconf import open_dict

from verl import DataProto
from verl.checkpoint_engine import CheckpointEngineManager
from verl.protocol import pad_dataproto_to_divisor
from verl.single_controller.ray import RayClassWithInitArgs
from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage
from verl.trainer.ppo.ray_trainer import Role
from verl.utils import tensordict_utils as tu
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.metric import reduce_metrics
from verl.utils.py_functional import rename_dict
from verl.utils.ray_utils import get_event_loop
from verl.workers.engine_workers import ActorRolloutRefWorker
from verl.workers.rollout.llm_server import LLMServerManager
from verl.workers.utils.padding import left_right_2_no_padding, no_padding_2_padding

from .config import ScoutConfig
from .teacher_prompt import render_prompt_ids

REWARD_KEYS = ("data_source", "reward_model", "extra_info", "uid")


def _pad(rows: list[list[int]], pad_id: int, left: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Token ids and attention mask of ``rows`` padded to a common width, on the left or on the right."""
    width = max(1, max(len(r) for r in rows))
    ids = np.full((len(rows), width), pad_id, dtype=np.int64)
    mask = np.zeros((len(rows), width), dtype=np.int64)
    for i, r in enumerate(rows):
        span = slice(width - len(r), width) if left else slice(0, len(r))
        ids[i, span], mask[i, span] = r, 1
    return torch.from_numpy(ids), torch.from_numpy(mask)


def sequence_batch(prompts: list[list[int]], responses: list[list[int]], pad_id: int, **non_tensors) -> DataProto:
    """verl's padded layout from token lists: left-padded prompts, right-padded responses."""
    p_ids, p_mask = _pad(prompts, pad_id, left=True)
    r_ids, r_mask = _pad(responses, pad_id, left=False)
    attention_mask = torch.cat([p_mask, r_mask], dim=1)
    return DataProto.from_dict(
        tensors={
            "prompts": p_ids,
            "responses": r_ids,
            "input_ids": torch.cat([p_ids, r_ids], dim=1),
            "attention_mask": attention_mask,
            "position_ids": (attention_mask.cumsum(dim=-1) - 1).clamp(min=0) * attention_mask,
            "response_mask": r_mask,
        },
        non_tensors={k: np.array(v, dtype=object) for k, v in non_tensors.items()},
    )


def row_tokens(batch: DataProto) -> tuple[list[list[int]], list[list[int]]]:
    """Unpadded prompt and response token ids of every row."""
    p_w = batch.batch["prompts"].shape[1]
    mask = batch.batch["attention_mask"].bool()
    prompts = [row[m].tolist() for row, m in zip(batch.batch["prompts"], mask[:, :p_w], strict=True)]
    responses = [row[m].tolist() for row, m in zip(batch.batch["responses"], mask[:, p_w:], strict=True)]
    return prompts, responses


class Teacher:
    """Owns the teacher worker group, its vLLM servers and its weight synchronisation."""

    def __init__(self, trainer):
        self.trainer = trainer
        self.scout: ScoutConfig = trainer.scout_config
        self.use_ref = self.scout.kl_coef > 0
        self.config = self._build_config(trainer.config.distillation.teacher_models.teacher_model)

        pool = trainer.resource_pool_manager.get_resource_pool(Role.TeacherModel)
        role = "actor_rollout_ref" if self.use_ref else "actor_rollout"
        worker = RayClassWithInitArgs(cls=ray.remote(ActorRolloutRefWorker), config=self.config, role=role)
        self.wg = trainer.ray_worker_group_cls(
            resource_pool=pool, ray_cls_with_init=worker, device_name=trainer.device_name
        )
        self.wg.init_model()

        server_config = deepcopy(trainer.config)
        with open_dict(server_config):
            server_config.actor_rollout_ref = self.config
        self.servers = LLMServerManager.create(config=server_config, worker_group=self.wg, rollout_resource_pool=pool)
        self.client = self.servers.get_client()
        self.weight_sync = CheckpointEngineManager(
            config=omega_conf_to_dataclass(self.config.rollout.checkpoint_engine),
            trainer=self.wg,
            replicas=self.servers.get_replicas(),
        )
        self.weight_sync.sleep_replicas()

        self.tokenizer = trainer.teacher_tokenizer
        self.pad_id = trainer.tokenizer.pad_token_id

    def _build_config(self, teacher):
        """The teacher's ``actor_rollout_ref`` config: the student's, with the teacher's model and training knobs."""
        cfg = deepcopy(self.trainer.config.actor_rollout_ref)
        with open_dict(cfg):
            cfg.model.path = teacher.model_path
            cfg.actor.optim.lr = self.scout.teacher_lr
            # The teacher is updated on ceil(S / f) of the S steps; its learning-rate schedule spans those updates.
            cfg.actor.optim.total_training_steps = math.ceil(
                self.trainer.total_training_steps / self.scout.update_interval
            )
            if self.scout.loss_agg_mode:
                cfg.actor.loss_agg_mode = self.scout.loss_agg_mode
            cfg.actor.use_kl_loss = self.use_ref
            cfg.actor.kl_loss_coef = self.scout.kl_coef
            cfg.actor.kl_loss_type = self.scout.kl_loss_type
            # The frozen reference only serves log-probs, so keep its parameters on the CPU between uses.
            cfg.ref.fsdp_config.param_offload = True
            cfg.rollout.n = self.scout.rollout_n
            cfg.rollout.tensor_model_parallel_size = teacher.inference.tensor_model_parallel_size
            cfg.rollout.gpu_memory_utilization = teacher.inference.gpu_memory_utilization
            cfg.rollout.server_name_suffix = "teacher"
        return cfg

    # ------------------------------------------------------------------ prompts
    def render_prompts(self, batch: DataProto) -> list[list[int]]:
        """Each row's prompt as the teacher sees it: its own chat template, or the student's prompt tokens."""
        if not self.trainer.config.distillation.teacher_own_chat_template:
            return row_tokens(batch)[0]
        kwargs = self.trainer.config.data.apply_chat_template_kwargs
        return [render_prompt_ids(self.tokenizer, m, kwargs) for m in batch.non_tensor_batch["raw_prompt"]]

    # ------------------------------------------------------------------ OPD supervision
    def log_probs(self, batch: DataProto, teacher_prompts: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        """Teacher log-prob of every student response token, laid out as verl's distillation loss expects.

        Returns ``teacher_logprobs`` and ``teacher_ids`` of shape ``(bsz, seq_len)`` in the student batch's layout,
        shifted by one like vLLM ``prompt_logprobs``: position ``p`` holds the log-prob of token ``p + 1``.
        """
        scored = sequence_batch(teacher_prompts, row_tokens(batch)[1], self.pad_id)
        response_log_probs = self._forward("compute_log_prob", scored)  # (bsz, max response length)

        input_ids = batch.batch["input_ids"]
        start = batch.batch["prompts"].shape[1] - 1
        end = start + response_log_probs.shape[1]
        assert end <= input_ids.shape[1]
        full = torch.zeros(input_ids.shape, dtype=torch.float32)
        full[:, start:end] = response_log_probs
        return full, input_ids.clone()

    # ------------------------------------------------------------------ teacher GRPO
    def grpo_update(self, batch: DataProto, prefix_lens: np.ndarray, teacher_prompts: list[list[int]]) -> dict:
        """One GRPO update on continuations of ``[teacher prompt + student prefix]`` (paper Eq. 1)."""
        responses = row_tokens(batch)[1]
        rows = [i for i, (lt, r) in enumerate(zip(prefix_lens, responses, strict=True)) if lt < len(r)]
        if not rows:
            return {"scout/teacher_rows": 0.0}
        prefixes = [responses[i][: prefix_lens[i]] for i in rows]
        contexts = [teacher_prompts[i] + p for i, p in zip(rows, prefixes, strict=True)]
        continuations = self._generate(contexts)

        # Each prefix is expanded to a group of K continuations that share its uid.
        k = self.scout.rollout_n
        group = [j for j in range(len(rows)) for _ in range(k)]
        info = {key: [batch.non_tensor_batch[key][rows[j]] for j in group] for key in REWARD_KEYS}
        cont = sequence_batch([contexts[j] for j in group], continuations, self.pad_id, **info)
        answers = [prefixes[j] + c for j, c in zip(group, continuations, strict=True)]
        scores = self._score([teacher_prompts[rows[j]] for j in group], answers, info)

        cont.batch["old_log_probs"] = self._forward("compute_log_prob", cont)
        if self.use_ref:
            cont.batch["ref_log_prob"] = self._forward("compute_ref_log_prob", cont)
        response_mask = cont.batch["response_mask"]
        token_scores = torch.zeros_like(response_mask, dtype=torch.float32)
        token_scores[torch.arange(len(scores)), (response_mask.sum(dim=-1) - 1).clamp(min=0)] = scores
        cont.batch["advantages"], cont.batch["returns"] = compute_grpo_outcome_advantage(
            token_level_rewards=token_scores,
            response_mask=response_mask,
            index=cont.non_tensor_batch["uid"],
            norm_adv_by_std_in_grpo=self.scout.norm_adv_by_std,
        )
        metrics = rename_dict(self._update(cont), "teacher/")

        groups = scores.view(-1, k)
        metrics.update(
            {
                "scout/teacher_rows": float(len(rows)),
                "scout/teacher_reward_mean": scores.mean().item(),
                "scout/teacher_zero_adv_group_frac": (groups.max(1).values == groups.min(1).values)
                .float()
                .mean()
                .item(),
                "scout/teacher_continuation_len_mean": response_mask.sum(-1).float().mean().item(),
            }
        )
        return metrics

    def _generate(self, contexts: list[list[int]]) -> list[list[int]]:
        """``rollout_n`` sampled continuations per context, context-major, from the token-in/token-out server."""
        rollout = self.trainer.config.actor_rollout_ref.rollout
        sampling = {"temperature": rollout.temperature, "top_p": rollout.top_p, "top_k": rollout.top_k}

        async def generate_all():
            requests = [
                self.client.generate(request_id=uuid4().hex, prompt_ids=c, sampling_params=dict(sampling))
                for c in contexts
                for _ in range(self.scout.rollout_n)
            ]
            return await asyncio.gather(*requests)

        # Wake vLLM with the latest teacher weights, generate, and put it back to sleep before any FSDP work.
        self.weight_sync.update_weights(self.trainer.global_steps)
        outputs = get_event_loop().run_until_complete(generate_all())
        self.weight_sync.sleep_replicas()
        return [list(o.token_ids) for o in outputs]

    def _score(self, prompts: list[list[int]], answers: list[list[int]], info: dict) -> torch.Tensor:
        """Reward of each full answer, i.e. ``student prefix + teacher continuation``.

        verl's reward managers decode only ``responses``, so the prefix must be part of the response here: grading
        the continuation alone would miss an answer, or a code block, that the student prefix already started.
        """
        graded = sequence_batch(prompts, answers, self.pad_id, **info)
        # The reward loop splits the batch evenly across its workers.
        graded, _ = pad_dataproto_to_divisor(graded, len(self.trainer.reward_loop_manager.reward_loop_workers))
        rm_scores = self.trainer._compute_reward_colocate(graded).batch["rm_scores"]
        return rm_scores.sum(dim=-1).float()[: len(answers)]

    # ------------------------------------------------------------------ worker calls
    def _padded(self, data: DataProto):
        """``data``'s tensors padded to a multiple of the teacher world size, as a no-padding tensordict."""
        tensors = data.select(batch_keys=list(data.batch.keys()), non_tensor_batch_keys=[])
        padded, _ = pad_dataproto_to_divisor(tensors, self.wg.world_size)
        padded.meta_info["temperature"] = self.trainer.config.actor_rollout_ref.rollout.temperature
        return left_right_2_no_padding(padded.to_tensordict())

    def _forward(self, method: str, data: DataProto) -> torch.Tensor:
        """Per-token log-probs of ``data``'s responses from ``compute_log_prob`` / ``compute_ref_log_prob``."""
        td = self._padded(data)
        tu.assign_non_tensor(td, calculate_entropy=False, compute_loss=False)
        out = getattr(self.wg, method)(td)
        return no_padding_2_padding(tu.get(out, "log_probs"), td).float()[: len(data)]

    def _update(self, data: DataProto) -> dict:
        """One optimizer step on the whole continuation batch."""
        td = self._padded(data)
        actor = self.trainer.config.actor_rollout_ref.actor
        tu.assign_non_tensor(
            td,
            calculate_entropy=False,
            distillation_use_topk=False,
            global_batch_size=len(td),
            mini_batch_size=len(td),
            epochs=actor.ppo_epochs,
            seed=actor.data_loader_seed,
            dataloader_kwargs={"shuffle": actor.shuffle},
            compute_loss=True,
        )
        return reduce_metrics(tu.get(self.wg.update_actor(td), "metrics"))
