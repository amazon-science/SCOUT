#!/bin/bash
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
# Train SCOUT on this machine, or on a running Ray cluster when started on its head node:
#   bash scripts/train.sh --config-name qwen3_4b_to_qwen3_1.7b_math [overrides]
# ENTRY selects another entry point: scout.opd (the OPD baseline) or scout.grpo (the 8B-DAPO teacher's GRPO recipe).
set -euo pipefail
export PYTHONUNBUFFERED=1
exec python -m "${ENTRY:-scout.main}" "$@"
