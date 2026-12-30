#!/bin/bash
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
#SBATCH --job-name=scout-eval
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --gpus-per-node=8
#SBATCH --output=%x-%j.out
# Example: run an evaluation module on one node, using all of its GPUs, e.g.
#   sbatch examples/slurm/one_node.slurm scout.eval.run --model <ckpt> --data-dir data --out-dir <out> --suite math
#   sbatch examples/slurm/one_node.slurm scout.eval.continuation run --student <s> --teacher <t> \
#       --data data/aime2025.parquet --out-dir <out>
set -euo pipefail
unset ROCR_VISIBLE_DEVICES
exec python -m "$@"
