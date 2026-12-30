# Changes to upstream verl

`third_party/verl` is [verl](https://github.com/verl-project/verl) at commit `74cebc50` (2026-06-03), trimmed to the
runtime package: `verl/` plus `setup.py`, `pyproject.toml`, `requirements.txt`, `README.md`, `LICENSE` and
`Notice.txt`. Removed from upstream: the `recipe` submodule (and `.gitmodules`), `tests/`, `examples/`, `docs/`,
`docker/`, `scripts/`, `verl/experimental/fully_async_policy/shell/`, `requirements-npu.txt`, `requirements-test.txt`,
`CONTRIBUTING.md`, the upstream repository tooling (`.github/`, `.pre-commit-config.yaml`, `.readthedocs.yaml`,
`.git-blame-ignore-revs`, `.gitignore`, `.vscode/`) and the coding-agent files (`AGENTS.md`, `CLAUDE.md`, `.agent/`,
`.claude/`, `.codex/`, `.gemini/`). The remaining files are byte-identical to upstream apart from the changes below,
each marked in the file it modifies. The changes are licensed under Apache 2.0, like verl.

| file | change | why |
|---|---|---|
| `verl/workers/config/rollout.py`, `verl/trainer/config/rollout/rollout.yaml` (+ the four generated `_generated_ppo_*.yaml`) | new `rollout.server_name_suffix` field | SCOUT runs a second hybrid engine (the trainable teacher); its vLLM servers need distinct Ray actor names |
| `verl/workers/rollout/llm_server.py` | pass `server_name_suffix` to the rollout replicas | as above |
| `verl/workers/rollout/vllm_rollout/vllm_rollout.py` | look the server up with the same suffix | so weight sync reaches the teacher's own server |
| `verl/workers/rollout/vllm_rollout/vllm_async_server.py` | `engine_kwargs.vllm.seed=s` seeds replica r with 1000 s + r, not s on every replica (unset: r, as upstream) | with one seed on every replica, the K requests of a group can sample identical outputs (flat teacher groups, zero gradient); the factor 1000 keeps runs with nearby s from sharing replica seeds |
| `verl/trainer/main_ppo.py` | `TaskRunner.trainer_cls` class attribute | lets `scout.main` substitute its trainer without copying `TaskRunner.run` |
| `verl/experimental/agent_loop/agent_loop.py` | rollout-time distillation only when a teacher client is given | SCOUT distills with its own trainable teacher, so the student's rollout must not query a frozen one |
| `verl/workers/config/distillation.py`, `verl/trainer/config/distillation/distillation.yaml` (+ the four generated `_generated_ppo_*.yaml`), `verl/experimental/agent_loop/agent_loop.py`, `verl/experimental/teacher_loop/teacher_manager.py` | new `distillation.teacher_own_chat_template` (default off, as upstream): the frozen teacher scores `[prompt in its own chat template] + [student response]`, its log-prob rows moved back to the student's prompt length | the paper's OPD baselines scored that way; e.g. Qwen3-1.7B renders `enable_thinking=False` as an empty `<think></think>` block that Qwen3-4B-Instruct-2507 never sees |
| `verl/utils/reward_score/math_verify.py` | rebuild the process pool when a worker dies | a broken pool otherwise makes every later reward a silent 0 |
| `verl/utils/reward_score/prime_code/testing_util.py`, `pyext_shim.py` (new) | stdlib fallback for `pyext.RuntimeModule` | `pyext` does not import on Python >= 3.11 |
