#!/bin/bash
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
#SBATCH --job-name=scout
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --exclusive
#SBATCH --gpus-per-node=8
#SBATCH --output=%x-%j.out
# Example: start a Ray cluster on the job's nodes, then run scripts/train.sh on its head node. Request as many nodes as
# the recipe's two pools need (trainer.nnodes + distillation.nnodes) and pass the recipe and overrides through:
#   sbatch --nodes=2 examples/slurm/train.slurm --config-name qwen3_4b_to_qwen3_1.7b_math [overrides]
# Run from the repository root with the environment activated. Adjust GPUS_PER_NODE and the #SBATCH lines to your cluster.
set -euo pipefail

gpus=${GPUS_PER_NODE:-8}
nodes=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
head_ip=$(srun --nodes=1 --ntasks=1 -w "${nodes[0]}" hostname --ip-address | awk '{print $1}')
port=$((20000 + SLURM_JOB_ID % 10000))
export RAY_TMPDIR=/tmp/ray_${SLURM_JOB_ID}
export RAY_ADDRESS=${head_ip}:${port}
unset ROCR_VISIBLE_DEVICES  # some Slurm GPU bindings set it; verl refuses it next to CUDA_VISIBLE_DEVICES
noroc="/usr/bin/env -u ROCR_VISIBLE_DEVICES"

stop_ray() {
    srun --overlap --nodes="$SLURM_JOB_NUM_NODES" --ntasks="$SLURM_JOB_NUM_NODES" ray stop --force >/dev/null 2>&1 || true
}
trap stop_ray EXIT

srun --nodes=1 --ntasks=1 -w "${nodes[0]}" $noroc ray start --head --node-ip-address="$head_ip" --port="$port" \
    --temp-dir="$RAY_TMPDIR" --dashboard-port=$((port + 1)) --num-gpus="$gpus" --block &
sleep 10
for node in "${nodes[@]:1}"; do
    srun --nodes=1 --ntasks=1 -w "$node" $noroc ray start --address="$RAY_ADDRESS" --num-gpus="$gpus" --block &
done

# Wait (up to 5 minutes) until every node's GPUs have joined the cluster.
want=$((SLURM_JOB_NUM_NODES * gpus)) have=0
for _ in $(seq 60); do
    have=$(python -c "import ray; ray.init(); print(int(ray.cluster_resources().get('GPU', 0)))" 2>/dev/null || echo 0)
    [ "$have" -ge "$want" ] && break
    sleep 5
done
[ "$have" -ge "$want" ] || { echo "only $have of $want GPUs joined the Ray cluster" >&2; exit 1; }

bash scripts/train.sh "$@"
