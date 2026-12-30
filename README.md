# SCOUT: On the Off-Policy Teacher in On-Policy Distillation

**ICLR 2027** · 📄 [Paper](https://arxiv.org/abs/2609.38360) · 📥 [PDF](https://arxiv.org/pdf/2609.38360) ·
🌐 [Project page](https://shrango.github.io/scout/)

In on-policy distillation (OPD), the student learns from its own trajectories under dense token-level supervision from
a stronger teacher. These trajectories are on-policy for the student but off-policy for the teacher: the teacher has to
supervise prefixes it would rarely write itself, and its ability to continue them degrades as they grow longer. SCOUT
(Student-COnditioned Updates of the Teacher) keeps standard OPD for the student and periodically trains the teacher
with reinforcement learning from verifiable rewards on continuations of the student's own prefixes, so that the teacher
adapts to the states the student actually visits.

<p align="center"><img src="assets/scout_overview.png" alt="SCOUT overview (paper Fig. 2)" width="90%"></p>

## 🗂️ Layout

```
scout/
  trainer.py         the SCOUT training loop: student OPD step, periodic teacher update
  teacher.py         the trainable teacher: continuations of student prefixes, GRPO update
  prefix.py          the student-prefix schedule
  reward.py          verifiable rewards (math answers, code tests)
  teacher_prompt.py  the teacher's prompt and the shared-vocabulary checks
  opd.py, grpo.py    the frozen-teacher OPD baseline, and verl's GRPO for the 8B-DAPO teacher
  config/            one recipe per teacher-student pair, plus the shared scout.yaml
  data/              dataset builders, from their public sources at pinned revisions
  eval/              generation, grading, the benchmark and continuation launchers, and the mean, standard deviation
                     and significance tests across independent training runs (aggregate.py)
scripts/train.sh     training launcher
examples/slurm/      optional Slurm wrappers
tests/               CPU tests
third_party/verl/    verl, trimmed to its runtime package; SCOUT's patches are listed in PATCHES.md
```

`scout/trainer.py` is the place to start reading. Each training step:

1. The student samples one response per prompt.
2. Every `scout.update_interval` steps (f = 10), the teacher samples `scout.rollout_n` (K = 8) continuations of
   `[prompt + student prefix]`, with a prefix ratio that grows linearly from 0 to 1 over training. Each prefix +
   continuation is graded with a verifiable reward, and the teacher takes a GRPO step on its own tokens, with a KL term
   to its initialization.
3. The student takes an OPD step on its full response, with the per-token advantage `log pi_T(y_t) - log pi_old(y_t)`
   from the updated teacher.
4. The student's new weights are loaded into its inference engine.

## ⚙️ Setup

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install --no-deps -r requirements.lock.txt
uv pip install --no-deps https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl
uv pip install --no-deps -e third_party/verl -e .
```

`requirements.lock.txt` pins the full environment (Python 3.12, CUDA 12). verl is installed in editable mode from
`third_party/verl`, because SCOUT relies on the patches made there. Grading LiveCodeBench also needs
[lcb_runner](https://github.com/LiveCodeBench/LiveCodeBench) (commit `28fef95`) on `PYTHONPATH`. Run every command
from the repository root.

## 🚀 The pipeline

### 📦 0. Data

The datasets are not redistributed. These commands build them from their public sources into `data/`, where the
recipes look for them:

```bash
python -m scout.data.train_math --out-dir data   # OpenR1-Math-46K-8192 -> openr1_math.parquet
python -m scout.data.train_code --out-dir data   # TACO-Verified -> taco.parquet, taco_val.parquet
python -m scout.data.train_dapo --out-dir data   # DAPO-Math-17k, deduplicated -> dapo_math.parquet (8B teacher)
python -m scout.data.benchmarks --out-dir data   # AIME 2024/2025, AMC23, HMMT, OlympiadBench, MATH-500, LCB v5, HumanEval+, MBPP
```

### 🏋️ 1. Training

| recipe | teacher -> student | training data | student + teacher GPUs |
|---|---|---|---|
| `qwen3_4b_to_qwen3_1.7b_math` | Qwen3-4B-Instruct-2507 -> Qwen3-1.7B | OpenR1-Math | 8 + 8 |
| `qwen3_4b_to_qwen3_1.7b_code` | Qwen3-4B-Instruct-2507 -> Qwen3-1.7B | TACO-Verified | 8 + 16 |
| `qwen3_8b_dapo_to_qwen3_1.7b_math` | Qwen3-8B-DAPO -> Qwen3-1.7B | OpenR1-Math | 8 + 16 |
| `skywork_or1_7b_to_r1_distill_1.5b_math` | Skywork-OR1-Math-7B -> DeepSeek-R1-Distill-Qwen-1.5B | OpenR1-Math | 8 + 16 |

The student and the teacher run on separate Ray resource pools: `trainer.nnodes` x `trainer.n_gpus_per_node` GPUs for
the student, and `distillation.nnodes` x `distillation.n_gpus_per_node` for the teacher. Override them to fit your
hardware. On one machine, run:

```bash
bash scripts/train.sh --config-name qwen3_4b_to_qwen3_1.7b_math
```

On several machines, start a Ray cluster (`ray start --head` on one node, `ray start --address=<head>:6379` on the
others) and run the same command on the head node; `examples/slurm/train.slurm` does this under Slurm.
`scout/config/scout.yaml` holds the hyperparameters shared by all recipes, and `scout/config.py` documents the `scout`
block.

The Qwen3-8B-DAPO teacher is not distributed. Train it with verl's GRPO, convert its last checkpoint to Hugging Face
format as in step 2, and pass it to the 8B recipe:

```bash
ENTRY=scout.grpo bash scripts/train.sh --config-name qwen3_8b_dapo_teacher_grpo
bash scripts/train.sh --config-name qwen3_8b_dapo_to_qwen3_1.7b_math \
    distillation.teacher_models.teacher_model.model_path=<teacher checkpoint>
```

Checkpoints of the student (`actor/`) and the teacher (`teacher/`) are written to
`checkpoints/scout/<trainer.experiment_name>`, and a run resumes from the latest one there. Common variations are
command-line overrides on any recipe:

| To | Add |
|---|---|
| train the frozen-teacher OPD baseline instead | `ENTRY=scout.opd`, `distillation.nnodes=1 trainer.balance_batch=true` |
| launch another independent run | `+actor_rollout_ref.rollout.engine_kwargs.vllm.seed=<s> trainer.experiment_name=<name>` |
| train the teacher on the original problem instead of a student prefix | `scout.rollout_from_prompt=true` |
| update the teacher every f steps | `scout.update_interval=<f>`; for frequent updates, lower `scout.teacher_lr` in proportion to f |
| train for more epochs | `trainer.total_epochs=<n>` |
| keep a checkpoint every N steps | `trainer.save_freq=<N> trainer.max_actor_ckpt_to_keep=null` |

### 📊 2. Evaluation

Convert a checkpoint to Hugging Face format (`teacher/` converts the same way), then generate and grade on one machine,
using all of its GPUs (or `--num-gpus N`):

```bash
python -m verl.model_merger merge --backend fsdp --local_dir <ckpt>/global_step_<N>/actor --target_dir <hf_dir>
python -m scout.eval.run --model <hf_dir> --data-dir data --out-dir <out> --suite math   # or --suite code
python -m scout.eval.aggregate --baseline OPD --method OPD=<out 1>,<out 2>,<out 3> --method SCOUT=<out 1>,<out 2>,<out 3>
```

The protocol follows the paper:
- **Sampling:** temperature 0.6, top-p 0.95, up to 16,384 new tokens.
- **Samples per problem:** 32 for AIME, AMC and HMMT; 16 for HumanEval+; 8 for MATH-500 and MBPP; 4 for OlympiadBench
  and LiveCodeBench.
- **Grading:** a math answer is correct if EvalScope's answer extraction, verl's boxed-answer grader or Math-Verify
  accepts it. HumanEval+ and MBPP programs run against their tests in a subprocess, with a 10 s limit each, and
  LiveCodeBench uses its official runner.
- **Statistics:** `score.py` reports avg@n and its standard error across the n repeated evaluations; `aggregate.py`
  reports the mean and standard deviation across runs and the significance tests of the paper's Appendix B.3. For code,
  add `--benches lcb_v5,humaneval_plus,mbpp`.

### 🔍 3. Teacher continuation

This study (Figs. 1 and 3 of the paper) measures how well a teacher continues reasoning written by the student. The
student writes 4 responses per problem, and the teacher continues each one from its first 10%, 20%, ..., 90% of tokens,
4 times. `summary.json` holds the accuracy and token counts for each prefix ratio:

```bash
python -m scout.eval.continuation run --student Qwen/Qwen3-1.7B --teacher Qwen/Qwen3-4B-Instruct-2507 \
    --data data/aime2025.parquet --out-dir cont/base
```

To continue the same student prefixes with another teacher, such as a trained one, pass
`--student-gens cont/base/student.jsonl`. Each teacher engine runs on `--teacher-tp` GPUs (default 2), since a prefix
plus a 16k-token continuation needs a long context.

## 🧩 Adapting to a new teacher-student pair

Copy a recipe and set the student (`actor_rollout_ref.model.path`), the teacher
(`distillation.teacher_models.teacher_model.model_path`), the two learning rates and the pool sizes. Student
chat-template options go in `data.apply_chat_template_kwargs` (e.g. `enable_thinking: false` for Qwen3). Register the
`data_source` of a new dataset, or a new reward, in `scout/reward.py`.

## ⚠️ Common pitfalls

- **A run resumes from any checkpoint under its name.** Give every run, seed and variation its own
  `trainer.experiment_name`; the OPD baseline appends `_opd` to its name.
- **The teacher and the student must share a vocabulary.** The teacher scores and continues the student's token ids
  as they are, and reads the prompt in its own chat template: Qwen3-1.7B, for example, renders `enable_thinking=False`
  as an empty `<think></think>` block that Qwen3-4B-Instruct-2507 never writes. At start-up, SCOUT checks both the
  shared vocabulary and the teacher's chat template.
- **Keep compile caches on local disk.** Many vLLM engines compiling into one Triton or TorchInductor cache on a
  network filesystem can fail at start-up; point `TRITON_CACHE_DIR` and `TORCHINDUCTOR_CACHE_DIR` at local disk.
- **HumanEval+ timing.** A few HumanEval+ programs run close to the 10 s limit, so their results can vary with machine
  load.

## ✅ Checking it works

```bash
# 1. CPU: recipes, prefix schedule, teacher batches, rewards (downloads three tokenizers from the Hub)
pytest tests

# 2. GPU: four SCOUT steps on one 8-GPU machine, a teacher update at every step, no checkpoint
bash scripts/train.sh --config-name qwen3_4b_to_qwen3_1.7b_math \
    trainer.n_gpus_per_node=4 distillation.n_gpus_per_node=4 \
    data.train_batch_size=16 actor_rollout_ref.actor.ppo_mini_batch_size=16 data.max_response_length=2048 \
    actor_rollout_ref.rollout.max_model_len=3073 scout.update_interval=1 scout.rollout_n=4 \
    trainer.total_training_steps=4 trainer.save_freq=-1 trainer.experiment_name=smoke
```

## 📝 Citation

```bibtex
@inproceedings{huang2027scout,
  title         = {On the Off-Policy Teacher in On-Policy Distillation},
  author        = {Huang, Langlin and Liu, Hao and Goswami, Mononito and Li, Xinyu and Jana, Prithwish and
                   Kanakaris, Nikos and Bl{\"o}baum, Patrick and Jain, Purak},
  booktitle     = {International Conference on Learning Representations (ICLR)},
  year          = {2027},
  eprint        = {2609.38360},
  archivePrefix = {arXiv}
}
```

## 🔬 Reproducibility

This code is being released solely for academic and scientific reproducibility purposes, in support of the methods
and findings described in the associated publication. Pull requests are not being accepted in order to maintain the
code exactly as it was used in the paper.

## 🔒 Security

See [CONTRIBUTING](CONTRIBUTING.md#security-issue-notifications) for more information.

## 📄 License

**CC BY-NC 4.0** (Creative Commons Attribution-NonCommercial 4.0 International) for the code and documentation
original to this repository; the full text is in `LICENSE`. Note the NonCommercial term: commercial use is not granted.

`third_party/verl/` keeps its upstream Apache 2.0 license, with its own `LICENSE` and `Notice.txt`, and SCOUT's patches
to it are Apache 2.0 too. `scout/eval/evalscope_math_parser.py` is copied from EvalScope (Apache 2.0). `NOTICE` states
which license applies to what. No dataset is redistributed: the builders in `scout/data/` download each one from its
public source, under its own terms.
