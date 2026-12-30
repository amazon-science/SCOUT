# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Grade one benchmark's generations and report avg@n with its per-run standard error.

Run j is the j-th sample of every problem, and ``sem`` is the standard deviation of the n run accuracies over
sqrt(n): the ± of an individual training run in the paper's tables. Per-sample correctness is written next to the
summary as ``<out>.correctness.jsonl``.

    python -m scout.eval.score --bench math --gens aime2024.jsonl --out aime2024.json
"""

import argparse
import json

import numpy as np

BENCHES = ("math", "humaneval", "humaneval_plus", "mbpp", "lcb")


def grade(bench: str, rows: list[dict], workers: int) -> list[bool]:
    if bench == "math":
        from .math_grader import grade_math

        return [grade_math(r["text"], r["ground_truth"]) for r in rows]
    from .code_grader import grade_lcb, grade_programs

    if bench == "lcb":
        return grade_lcb([(r["question_id"], r["text"]) for r in rows], workers)
    return grade_programs(bench, [(r["text"], r["ground_truth"]) for r in rows], workers)


def read_gens(path: str) -> tuple[list[dict], int]:
    """Generation rows sorted by (index, sample), and the number of samples per problem."""
    with open(path) as f:
        rows = sorted((json.loads(line) for line in f if line.strip()), key=lambda r: (r["index"], r["sample"]))
    n = 1 + max(r["sample"] for r in rows)
    keys = [(r["index"], r["sample"]) for r in rows]
    if keys != [(i, j) for i in sorted({i for i, _ in keys}) for j in range(n)]:
        raise ValueError(f"{path}: every problem needs samples 0..{n - 1}, each exactly once")
    return rows, n


def summarize(bench: str, correct: list[bool], n: int) -> dict:
    acc = np.array(correct, dtype=float).reshape(-1, n)  # problems x runs
    per_run = acc.mean(axis=0)
    return {
        "bench": bench,
        "num_problems": acc.shape[0],
        "n": n,
        "avg_at_n": float(acc.mean()),
        "sem": float(per_run.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0,
        "per_run_acc": per_run.tolist(),
        "pass_at_n": float(acc.max(axis=1).mean()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bench", required=True, choices=BENCHES)
    parser.add_argument("--gens", required=True, help=".jsonl from scout.eval.generate")
    parser.add_argument("--out", required=True, help="summary .json")
    parser.add_argument("--workers", type=int, default=48, help="parallel code-execution workers")
    args = parser.parse_args()

    rows, n = read_gens(args.gens)
    correct = grade(args.bench, rows, args.workers)
    summary = summarize(args.bench, correct, n)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    with open(args.out.removesuffix(".json") + ".correctness.jsonl", "w") as f:
        for r, c in zip(rows, correct, strict=True):
            f.write(json.dumps({"index": r["index"], "sample": r["sample"], "correct": bool(c)}) + "\n")
    print(
        f"{args.bench}: avg@{summary['n']} = {100 * summary['avg_at_n']:.2f} ± {100 * summary['sem']:.2f} "
        f"over {summary['num_problems']} problems, pass@{summary['n']} = {100 * summary['pass_at_n']:.2f}"
    )


if __name__ == "__main__":
    main()
