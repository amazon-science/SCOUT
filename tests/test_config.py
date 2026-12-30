# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Every recipe composes against verl's config and carries the paper's hyperparameters (Appendix B.1)."""

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

import scout
from scout.config import ScoutConfig
from scout.main import resolve_data_paths, resolve_reward
from scout.opd import opd_config
from scout.trainer import check_config
from verl.experimental.teacher_loop.teacher_manager import _get_teacher_sampling_params
from verl.utils.config import omega_conf_to_dataclass

CONFIG_DIR = str(Path(scout.__file__).parent / "config")
PAPER = dict(student_lr=5e-6, prompt_len=1024, epochs=1, teacher_nodes=2, temperature=1.0, top_p=1.0)
RECIPES = {  # each recipe's departures from PAPER
    "qwen3_4b_to_qwen3_1.7b_math": dict(teacher_nodes=1),
    "qwen3_4b_to_qwen3_1.7b_code": dict(prompt_len=1536, epochs=3),
    "qwen3_8b_dapo_to_qwen3_1.7b_math": dict(student_lr=3e-6),
    "skywork_or1_7b_to_r1_distill_1.5b_math": dict(student_lr=3e-6, temperature=0.6, top_p=0.95),
}
REQUIRED = ["distillation.teacher_models.teacher_model.model_path=t"]  # the 8B recipe's teacher is not distributed


def load(recipe, overrides=(), resolve=True):
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        cfg = compose(config_name=recipe, overrides=REQUIRED + list(overrides))
    if resolve:
        OmegaConf.resolve(cfg)
    return cfg


@pytest.mark.parametrize("recipe", RECIPES)
def test_recipe_matches_paper(recipe):
    want = {**PAPER, **RECIPES[recipe]}
    cfg = load(recipe)
    actor, rollout = cfg.actor_rollout_ref.actor, cfg.actor_rollout_ref.rollout
    loss = cfg.distillation.distillation_loss
    scout = omega_conf_to_dataclass(cfg.scout, dataclass_type=ScoutConfig)

    # Table 6 / 7
    seq_len = want["prompt_len"] + 16384
    assert (cfg.data.max_prompt_length, cfg.data.max_response_length) == (want["prompt_len"], 16384)
    assert rollout.max_model_len == seq_len + 1
    assert actor.ppo_max_token_len_per_gpu * actor.ulysses_sequence_parallel_size >= seq_len
    assert (rollout.n, cfg.data.train_batch_size, actor.ppo_mini_batch_size, actor.ppo_epochs) == (1, 128, 128, 1)
    assert (rollout.temperature, rollout.top_p) == (want["temperature"], want["top_p"])
    assert (actor.clip_ratio, actor.optim.lr_scheduler_type) == (0.2, "constant")
    assert cfg.trainer.total_epochs == want["epochs"]
    # Table 8
    assert (actor.optim.lr, scout.teacher_lr) == (want["student_lr"], 5e-6)
    # Sec. 3.2 / B.1 / B.2: K1 OPD for the student, GRPO (n=8, beta=0.001) every 10 steps for the teacher
    assert (loss.loss_mode, loss.use_policy_gradient, loss.use_task_rewards) == ("k1", True, False)
    assert (scout.update_interval, scout.rollout_n, scout.kl_coef) == (10, 8, 0.001)
    assert scout.norm_adv_by_std and scout.loss_agg_mode is None  # plain GRPO, the actor's token-mean
    assert not scout.rollout_from_prompt
    assert cfg.distillation.nnodes == want["teacher_nodes"] and not actor.use_kl_loss


def test_dapo_teacher_recipe_matches_paper():
    # Table 2: Qwen3-8B, GRPO on DAPO-Math-17k, batch 64, n = 8, lr 1e-6, the same 16,384-token responses as SCOUT
    cfg = load("qwen3_8b_dapo_teacher_grpo")
    actor, rollout = cfg.actor_rollout_ref.actor, cfg.actor_rollout_ref.rollout
    assert (cfg.actor_rollout_ref.model.path, cfg.algorithm.adv_estimator) == ("Qwen/Qwen3-8B", "grpo")
    assert (cfg.data.train_batch_size, actor.ppo_mini_batch_size, rollout.n) == (64, 64, 8)
    assert (actor.optim.lr, cfg.data.max_response_length, cfg.trainer.total_epochs) == (1e-6, 16384, 1)
    assert not actor.use_kl_loss and not cfg.algorithm.use_kl_in_reward
    assert cfg.reward.custom_reward_function.path is None  # verl's default boxed-answer grader


@pytest.mark.parametrize("recipe", RECIPES)
def test_recipe_passes_start_up_checks(recipe):
    check_config(resolve_reward(load(recipe)))


@pytest.mark.parametrize(
    "override, message",
    [
        ("actor_rollout_ref.rollout.name=sglang", "vLLM"),
        ("actor_rollout_ref.rollout.n=2", "one student response"),
        ("trainer.balance_batch=true", "balance_batch"),
        ("distillation.enabled=false", "on-policy distillation"),
        ("distillation.distillation_loss.use_task_rewards=true", "on-policy distillation"),
        ("distillation.distillation_loss.use_policy_gradient=false", "on-policy distillation"),
        ("distillation.distillation_loss.loss_mode=forward_kl_topk", "top-k"),
        ("algorithm.adv_estimator=gae", "critic"),
        ("reward.sandbox_fusion.url=http://localhost:8080/run_code", "sandbox_fusion"),
    ],
)
def test_unsupported_setting_is_rejected(override, message):
    with pytest.raises(ValueError, match=message):
        check_config(resolve_reward(load("qwen3_4b_to_qwen3_1.7b_math", [override])))


def test_invalid_scout_config_is_rejected():
    with pytest.raises(ValueError):
        ScoutConfig(update_interval=0)
    with pytest.raises(ValueError):
        ScoutConfig(rollout_n=1)
    with pytest.raises(ValueError):
        ScoutConfig(kl_coef=-0.1)


def test_reward_defaults_to_scout_reward_and_keeps_user_choice():
    default = resolve_reward(load("qwen3_4b_to_qwen3_1.7b_math")).reward.custom_reward_function
    assert default.path.endswith("scout/reward.py") and default.name == "compute_score"
    custom = resolve_reward(load("qwen3_4b_to_qwen3_1.7b_math", ["reward.custom_reward_function.path=/my/reward.py"]))
    assert custom.reward.custom_reward_function.path == "/my/reward.py"


@pytest.mark.parametrize("recipe", RECIPES)
def test_recipe_runs_as_the_opd_baseline(recipe):
    cfg = opd_config(load(recipe, ["distillation.nnodes=1"], resolve=False))  # unresolved, as Hydra passes it
    OmegaConf.resolve(cfg)
    assert cfg.trainer.default_local_dir.endswith(f"/{recipe}_opd")  # never resumes the SCOUT run's checkpoints
    distillation = omega_conf_to_dataclass(cfg.distillation)
    teacher = distillation.teacher_models["default"]
    _get_teacher_sampling_params(teacher, distillation.distillation_loss)  # raises unless the teacher scores at T = 1
    assert teacher.inference.max_model_len == cfg.actor_rollout_ref.rollout.max_model_len
    assert distillation.teacher_own_chat_template and teacher.num_replicas == 4  # one node at tensor parallel 2


def test_teacher_grpo_recipe_is_not_run_by_scout_main():
    with pytest.raises(ValueError, match="ENTRY=scout.grpo"):
        check_config(resolve_reward(load("qwen3_8b_dapo_teacher_grpo")))


def test_data_paths_resolve_against_the_launch_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = resolve_data_paths(load("qwen3_4b_to_qwen3_1.7b_code"))
    assert (cfg.data.train_files, cfg.data.val_files) == (
        str(tmp_path / "data/taco.parquet"),
        str(tmp_path / "data/taco_val.parquet"),
    )
    cfg = OmegaConf.create({"data": {"train_files": ["a.parquet", "hdfs://x/b.parquet"], "val_files": "~/v.parquet"}})
    cfg = resolve_data_paths(cfg)
    assert list(cfg.data.train_files) == [str(tmp_path / "a.parquet"), "hdfs://x/b.parquet"]
    assert cfg.data.val_files == str(Path("~/v.parquet").expanduser())


def test_only_the_undistributed_teacher_must_be_given():
    # A "???" in a recipe would be a no-op: Hydra merges it over verl's defaults, which never yields MISSING.
    assert not [p.name for p in Path(CONFIG_DIR).glob("*.yaml") if "???" in p.read_text()]
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        cfg = compose(config_name="qwen3_8b_dapo_to_qwen3_1.7b_math")
    with pytest.raises(ValueError, match="teacher_model.model_path"):
        check_config(resolve_reward(cfg))
