# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Sample ``n`` responses per prompt of a benchmark parquet with vLLM, writing one JSON line per sample.

Decoding follows the paper: temperature 0.6, top-p 0.95, at most 16384 new tokens, chat template with thinking off.
``--num-shards/--shard-idx`` take every k-th problem; rows keep their parquet index, so shard outputs concatenate.

    python -m scout.eval.generate --model CKPT --data aime2024.parquet --n 32 --out aime2024.jsonl
"""

import argparse
import json

import pandas as pd
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

TEMPERATURE = 0.6
TOP_P = 0.95
MAX_TOKENS = 16384


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True, help="parquet from scout.data.benchmarks")
    parser.add_argument("--out", required=True, help="output .jsonl")
    parser.add_argument(
        "--n",
        type=int,
        required=True,
        help="samples per problem; paper: 32 AIME/AMC/HMMT, 16 HumanEval+, 8 MATH-500/MBPP, 4 OlympiadBench/LCB",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=0, help="0 = off (benchmarks); the continuation study used 20")
    parser.add_argument("--tp", type=int, default=1, help="tensor-parallel size")
    parser.add_argument("--gpu-mem", type=float, default=0.85, help="vLLM gpu_memory_utilization")
    parser.add_argument("--max-model-len", type=int, default=18432, help="17408 for math, 18432 for code")
    parser.add_argument("--chat-template-kwargs", type=json.loads, default='{"enable_thinking": false}')
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-idx", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.shard_idx < args.num_shards:
        parser.error("need 0 <= --shard-idx < --num-shards")

    df = pd.read_parquet(args.data).iloc[args.shard_idx :: args.num_shards]
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    prompts = [
        tokenizer.apply_chat_template(list(p), tokenize=False, add_generation_prompt=True, **args.chat_template_kwargs)
        for p in df["prompt"]
    ]
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        gpu_memory_utilization=args.gpu_mem,
        max_model_len=args.max_model_len,
        seed=args.seed,
        trust_remote_code=True,
    )
    sampling = SamplingParams(n=args.n, temperature=TEMPERATURE, top_p=TOP_P, top_k=args.top_k, max_tokens=MAX_TOKENS)
    outputs = llm.generate(prompts, sampling)

    with open(args.out, "w") as f:
        for (index, r), out in zip(df.iterrows(), outputs, strict=True):
            fields = {"index": int(index), "ground_truth": str(r["reward_model"]["ground_truth"])}
            if "question_id" in r["extra_info"]:
                fields["question_id"] = str(r["extra_info"]["question_id"])
            for j, c in enumerate(out.outputs):
                f.write(json.dumps({**fields, "sample": j, "n_tokens": len(c.token_ids), "text": c.text}) + "\n")
    print(f"{len(df)} problems x {args.n} samples -> {args.out}")


if __name__ == "__main__":
    main()
