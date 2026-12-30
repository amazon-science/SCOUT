# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Teacher continuation from student prefixes (paper Fig. 1 and Fig. 3).

The student's responses come from ``scout.eval.generate`` (4 per problem, top-k 20). Each response is truncated to
its first ``ratio`` fraction of tokens, and the teacher continues the prefix ``--n`` times; ``prefix + continuation`` is
graded with the math grader. Ratio 0 is the teacher alone and ratio 1 the student's own response. The teacher sees
the problem in its own chat template followed by the student's prefix, as in training (``scout/teacher_prompt.py``).

    python -m scout.eval.continuation run --student S --teacher T --data aime2025.parquet --out-dir OUT [--num-gpus N]

``run`` writes the student's responses (``student.jsonl``; pass ``--student-gens`` to reuse another run's, e.g. to
continue the same prefixes with a trained teacher) and the teacher's continuations, then ``summary.json``. The
``teacher`` and ``summarize`` subcommands are its two stages.
"""

import argparse
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np
import pandas as pd

TEMPERATURE = 0.6
TOP_P = 0.95
TOP_K = 20
MAX_TOKENS = 16384


def read_jsonl(paths: list[str]) -> list[dict]:
    rows = []
    for path in paths:
        with open(path) as f:
            rows += [json.loads(line) for line in f if line.strip()]
    return rows


def truncate(text: str, tokenizer, ratio: float) -> tuple[str, int, int]:
    """The first ``ratio`` of ``text``'s tokens (at least one) as text, with the kept and total token counts."""
    ids = tokenizer.encode(text, add_special_tokens=False)
    keep = max(1, int(len(ids) * ratio))
    return tokenizer.decode(ids[:keep], skip_special_tokens=False), keep, len(ids)


def accuracy(rows: list[dict]) -> tuple[float, float]:
    """Mean correctness over all rows, and its standard error over problems (each problem's mean is one draw)."""
    by_problem = defaultdict(list)
    for r in rows:
        by_problem[r["index"]].append(float(r["correct"]))
    means = np.array([np.mean(v) for v in by_problem.values()])
    sem = means.std(ddof=1) / np.sqrt(len(means)) if len(means) > 1 else 0.0
    return float(np.mean([float(r["correct"]) for r in rows])), float(sem)


def run_teacher(args):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    from scout.eval.math_grader import grade_math
    from scout.teacher_prompt import check_shared_vocab

    tokenizer = AutoTokenizer.from_pretrained(args.teacher)
    df = pd.read_parquet(args.data)
    prompts = {
        int(i): tokenizer.apply_chat_template(
            list(r["prompt"]), tokenize=False, add_generation_prompt=True, **args.chat_template_kwargs
        )
        for i, r in df.iterrows()
    }
    answers = {int(i): str(r["reward_model"]["ground_truth"]) for i, r in df.iterrows()}
    ratios = sorted(args.ratios)
    if ratios == [0.0]:
        units = [{"index": i, "sample": 0, "text": ""} for i in sorted(prompts)]
    elif all(0 < r < 1 for r in ratios):
        if not (args.student_gens and args.student):
            raise SystemExit("ratios in (0, 1) need --student-gens and --student")
        check_shared_vocab(AutoTokenizer.from_pretrained(args.student), tokenizer)
        units = sorted(read_jsonl(args.student_gens), key=lambda r: (r["index"], r["sample"]))
    else:
        raise SystemExit("pass either --ratios 0 or ratios strictly between 0 and 1")
    units = units[args.shard_idx :: args.num_shards]

    llm = LLM(
        model=args.teacher,
        tensor_parallel_size=args.tp,
        gpu_memory_utilization=args.gpu_mem,
        max_model_len=args.max_model_len,
        seed=args.seed,
        trust_remote_code=True,
    )
    sampling = SamplingParams(
        n=args.n, temperature=TEMPERATURE, top_p=TOP_P, top_k=TOP_K, max_tokens=MAX_TOKENS, seed=args.seed
    )
    os.makedirs(args.out_dir, exist_ok=True)
    for ratio in ratios:
        cut = [truncate(u["text"], tokenizer, ratio) if ratio > 0 else ("", 0, 0) for u in units]
        outputs = llm.generate(
            [prompts[u["index"]] + prefix for u, (prefix, _, _) in zip(units, cut, strict=True)], sampling
        )
        path = os.path.join(args.out_dir, f"ratio_{ratio:.1f}.{args.shard_idx}.jsonl")
        with open(path, "w") as f:
            for u, (prefix, kept, total), out in zip(units, cut, outputs, strict=True):
                for t, c in enumerate(out.outputs):
                    row = {
                        "index": u["index"],
                        "sample": u["sample"],
                        "teacher_sample": t,
                        "ratio": ratio,
                        "prefix_tokens": kept,
                        "student_tokens": total,
                        "n_tokens": len(c.token_ids),
                        "correct": grade_math(prefix + c.text, answers[u["index"]]),
                    }
                    f.write(json.dumps(row) + "\n")
        print(f"ratio {ratio:.1f}: {len(units)} units x {args.n} -> {path}")


def run_summarize(args):
    from scout.eval.math_grader import grade_math

    student = read_jsonl(args.student_gens)
    for r in student:
        r["correct"] = grade_math(r["text"], r["ground_truth"])
    by_ratio = {"1.0": student}
    for path in glob.glob(os.path.join(args.out_dir, "ratio_*.jsonl")):
        ratio = re.match(r"ratio_(\d\.\d)\.", os.path.basename(path)).group(1)
        by_ratio.setdefault(ratio, []).extend(read_jsonl([path]))
    summary = {}
    print(f"{'ratio':>5} {'acc %':>7} {'sem':>5} {'rows':>5} {'prefix tok':>10} {'cont tok':>8}")
    for ratio in sorted(by_ratio, key=float):
        rows = by_ratio[ratio]
        acc, sem = accuracy(rows)
        prefix = float(np.mean([r.get("prefix_tokens", 0) for r in rows])) if ratio != "1.0" else 0.0
        cont = float(np.mean([r["n_tokens"] for r in rows]))
        summary[ratio] = {"acc": acc, "sem": sem, "rows": len(rows), "prefix_tokens": prefix, "cont_tokens": cont}
        print(f"{ratio:>5} {100 * acc:7.2f} {100 * sem:5.2f} {len(rows):5d} {prefix:10.0f} {cont:8.0f}")
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


def run_all(args):
    from .launch import Task, local_gpus, run

    gpus, out = local_gpus(args.num_gpus), args.out_dir
    os.makedirs(out, exist_ok=True)
    tp, gens = args.teacher_tp, os.path.join(out, "student.jsonl")
    teacher = ["scout.eval.continuation", "teacher", "--teacher", args.teacher, "--student", args.student,
               "--data", args.data, "--out-dir", out, "--tp", str(tp)]  # fmt: skip
    # Stage 1: the student's responses (unless given) and the teacher alone (ratio 0), side by side.
    tasks = [] if args.student_gens else [
        Task(f"student.{s}", ["scout.eval.generate", "--model", args.student, "--data", args.data, "--n", "4",
                              "--top-k", "20", "--max-model-len", "17408", "--shard-idx", str(s), "--num-shards", "2",
                              "--out", os.path.join(out, f"student.{s}.jsonl")])
        for s in range(2)
    ]  # fmt: skip
    shards = max(1, (len(gpus) - len(tasks)) // tp)
    tasks += [Task(f"teacher.r0.{s}", teacher + ["--ratios", "0", "--shard-idx", str(s), "--num-shards", str(shards)],
                   gpus=tp) for s in range(shards)]  # fmt: skip
    run(tasks, gpus, os.path.join(out, "logs"))
    paths = args.student_gens or [os.path.join(out, f"student.{s}.jsonl") for s in range(2)]
    responses = "".join(open(path).read() for path in paths)  # read first: a given file may be ``gens`` itself
    with open(gens, "w") as f:
        f.write(responses)
    # Stage 2: prefix ratios 0.1-0.9.
    ratios = [f"{r / 10:.1f}" for r in range(1, 10)]
    shards = max(1, len(gpus) // tp)
    tasks = [Task(f"teacher.{s}", teacher + ["--student-gens", gens, "--ratios", *ratios, "--shard-idx", str(s),
                                             "--num-shards", str(shards)], gpus=tp) for s in range(shards)]  # fmt: skip
    run(tasks, gpus, os.path.join(out, "logs"))
    run_summarize(argparse.Namespace(student_gens=[gens], out_dir=out))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    everything = sub.add_parser("run", help="the whole study on this machine's GPUs")
    everything.add_argument("--student", required=True)
    everything.add_argument("--teacher", required=True)
    everything.add_argument("--data", required=True, help="benchmark parquet from scout.data.benchmarks")
    everything.add_argument("--out-dir", required=True)
    everything.add_argument("--student-gens", nargs="+", help="reuse these student responses")
    everything.add_argument("--num-gpus", type=int, help="default: every visible GPU")
    everything.add_argument("--teacher-tp", type=int, default=2, help="GPUs per teacher engine (prefix + 16k tokens)")
    teacher = sub.add_parser("teacher", help="continue student prefixes with the teacher")
    teacher.add_argument("--teacher", required=True)
    teacher.add_argument("--student", help="student model, to check the shared vocabulary")
    teacher.add_argument("--data", required=True, help="benchmark parquet from scout.data.benchmarks")
    teacher.add_argument("--student-gens", nargs="+", help="student responses from scout.eval.generate")
    teacher.add_argument("--ratios", nargs="+", type=float, required=True)
    teacher.add_argument("--out-dir", required=True)
    teacher.add_argument("--n", type=int, default=4, help="teacher continuations per prefix")
    teacher.add_argument("--seed", type=int, default=0)
    teacher.add_argument("--tp", type=int, default=2, help="tensor-parallel size")
    teacher.add_argument("--gpu-mem", type=float, default=0.9)
    teacher.add_argument("--max-model-len", type=int, default=32768, help="prefix (<= 16384) + continuation")
    teacher.add_argument("--chat-template-kwargs", type=json.loads, default='{"enable_thinking": false}')
    teacher.add_argument("--num-shards", type=int, default=1)
    teacher.add_argument("--shard-idx", type=int, default=0)
    summarize = sub.add_parser("summarize", help="accuracy and token counts per prefix ratio")
    summarize.add_argument("--student-gens", nargs="+", required=True)
    summarize.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    {"run": run_all, "teacher": run_teacher, "summarize": run_summarize}[args.cmd](args)


if __name__ == "__main__":
    main()
