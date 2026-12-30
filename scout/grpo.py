# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""verl's GRPO trainer on a recipe in ``scout/config``, used to train the Qwen3-8B-DAPO teacher:

ENTRY=scout.grpo bash scripts/train.sh --config-name qwen3_8b_dapo_teacher_grpo [overrides]
"""

import hydra

from verl.experimental.reward_loop import migrate_legacy_reward_impl
from verl.trainer.main_ppo import run_ppo
from verl.utils.device import auto_set_device

from .main import resolve_data_paths


@hydra.main(config_path="config", config_name="qwen3_8b_dapo_teacher_grpo", version_base=None)
def main(config):
    auto_set_device(config)
    run_ppo(resolve_data_paths(migrate_legacy_reward_impl(config)))


if __name__ == "__main__":
    main()
