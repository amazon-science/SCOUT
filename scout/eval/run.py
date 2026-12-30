# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Evaluate a Hugging Face checkpoint on the math or code benchmarks, using the GPUs of this machine.

Each benchmark shard is one vLLM generation on ``--tp`` GPUs, and as many run at once as there are GPUs; the
samples are then graded. Samples per problem follow the paper (Table 9): 32 for AIME 2024/2025, AMC23 and HMMT, 8 for
MATH-500 and MBPP, 16 for HumanEval+, 4 for OlympiadBench and LiveCodeBench.

    python -m scout.eval.run --model CKPT --data-dir data --out-dir OUT --suite math [--num-gpus N]
"""

import argparse
import os
import subprocess
import sys

from .launch import Task, local_gpus, run

# suite: (max_model_len, [(benchmark parquet, samples per problem, shards, scorer)])
SUITES = {
    "math": (
        17408,
        [
            ("aime2024", 32, 1, "math"),
            ("aime2025", 32, 1, "math"),
            ("amc23", 32, 1, "math"),
            ("hmmt", 32, 1, "math"),
            ("olympiadbench", 4, 2, "math"),
            ("math500", 8, 2, "math"),
        ],
    ),
    "code": (18432, [("lcb_v5", 4, 6, "lcb"), ("humaneval", 16, 1, "humaneval_plus"), ("mbpp", 8, 1, "mbpp")]),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="Hugging Face checkpoint")
    parser.add_argument("--data-dir", required=True, help="parquets from scout.data.benchmarks")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--suite", choices=SUITES, default="math")
    parser.add_argument("--num-gpus", type=int, help="default: every visible GPU")
    parser.add_argument("--tp", type=int, default=1, help="tensor-parallel size of each generation")
    args = parser.parse_args()

    max_model_len, benches = SUITES[args.suite]
    tasks = [
        Task(
            f"{bench}.{shard}",
            ["scout.eval.generate", "--model", args.model, "--data", os.path.join(args.data_dir, f"{bench}.parquet"),
             "--n", str(n), "--tp", str(args.tp), "--max-model-len", str(max_model_len),
             "--shard-idx", str(shard), "--num-shards", str(shards),
             "--out", os.path.join(args.out_dir, f"{bench}.{shard}.jsonl")],
            gpus=args.tp,
        )
        for bench, n, shards, _ in benches
        for shard in range(shards)
    ]  # fmt: skip
    run(tasks, local_gpus(args.num_gpus), os.path.join(args.out_dir, "logs"))

    for bench, _, shards, scorer in benches:
        gens = os.path.join(args.out_dir, f"{bench}.jsonl")
        with open(gens, "w") as out:
            for shard in range(shards):
                with open(os.path.join(args.out_dir, f"{bench}.{shard}.jsonl")) as f:
                    out.write(f.read())
        name = "humaneval_plus" if scorer == "humaneval_plus" else bench
        subprocess.run(
            [sys.executable, "-m", "scout.eval.score", "--bench", scorer, "--gens", gens,
             "--out", os.path.join(args.out_dir, f"{name}.json")],
            check=True,
        )  # fmt: skip


if __name__ == "__main__":
    main()
