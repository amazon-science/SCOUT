# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""SCOUT entry point: ``python -m scout.main --config-name <recipe> [overrides]``."""

import os
from pathlib import Path

import hydra
import ray
from omegaconf import open_dict

from verl.experimental.reward_loop import migrate_legacy_reward_impl
from verl.trainer.main_ppo import TaskRunner, run_ppo
from verl.utils.device import auto_set_device

from .trainer import ScoutTrainer, check_config


class ScoutTaskRunner(TaskRunner):
    trainer_cls = ScoutTrainer


def resolve_data_paths(config):
    """``data.train_files`` and ``data.val_files`` as absolute paths: the recipes' ``data/...`` paths are relative to
    the launch directory, while the datasets are read in a Ray worker that may run elsewhere."""

    def absolute(path):
        return path if "://" in path else os.path.abspath(os.path.expanduser(path))

    with open_dict(config):
        for key in ("train_files", "val_files"):
            files = config.data[key]
            config.data[key] = absolute(files) if isinstance(files, str) else [absolute(f) for f in files]
    return config


def resolve_reward(config):
    """verl's reward config, defaulting to ``scout/reward.py``."""
    config = migrate_legacy_reward_impl(config)
    if config.reward.custom_reward_function.path is None:
        with open_dict(config):
            config.reward.custom_reward_function.path = str(Path(__file__).with_name("reward.py"))
            config.reward.custom_reward_function.name = "compute_score"
    return config


@hydra.main(config_path="config", config_name="qwen3_4b_to_qwen3_1.7b_math", version_base=None)
def main(config):
    auto_set_device(config)
    config = resolve_data_paths(resolve_reward(config))
    check_config(config)
    run_ppo(config, task_runner_class=ray.remote(num_cpus=1)(ScoutTaskRunner))


if __name__ == "__main__":
    main()
