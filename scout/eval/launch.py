# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Run commands on the local GPUs, as many at once as fit, each on its own ``CUDA_VISIBLE_DEVICES``."""

import os
import subprocess
import sys
import time
from dataclasses import dataclass


@dataclass
class Task:
    name: str
    args: list[str]  # arguments to ``python -m``
    gpus: int = 1


def local_gpus(requested: int | None = None) -> list[str]:
    """GPU ids from ``CUDA_VISIBLE_DEVICES``, else ``nvidia-smi``; the first ``requested`` if given."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible:
        gpus = [g for g in visible.split(",") if g]
    else:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=True).stdout
        gpus = [str(i) for i, line in enumerate(out.splitlines()) if line.startswith("GPU ")]
    if requested:
        if requested > len(gpus):
            raise SystemExit(f"asked for {requested} GPUs, found {len(gpus)}")
        gpus = gpus[:requested]
    if not gpus:
        raise SystemExit("no GPUs found")
    return gpus


def run(tasks: list[Task], gpus: list[str], log_dir: str) -> None:
    """Run ``tasks`` in order of submission, starting each as soon as enough GPUs are free; fail if any fails."""
    os.makedirs(log_dir, exist_ok=True)
    if any(t.gpus > len(gpus) for t in tasks):
        raise SystemExit(f"a task needs more GPUs than the {len(gpus)} available")
    pending, running, failed, free = list(tasks), [], [], list(gpus)
    while pending or running:
        for task in list(pending):
            if task.gpus > len(free):
                continue
            mine, free = free[: task.gpus], free[task.gpus :]
            log = open(os.path.join(log_dir, f"{task.name}.log"), "w")
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(mine)}
            proc = subprocess.Popen([sys.executable, "-m", *task.args], env=env, stdout=log, stderr=subprocess.STDOUT)
            running.append((task, proc, mine, log))
            pending.remove(task)
            print(f"started {task.name} on GPU {','.join(mine)}", flush=True)
        time.sleep(5)
        for entry in list(running):
            task, proc, mine, log = entry
            if proc.poll() is None:
                continue
            running.remove(entry)
            log.close()
            free += mine
            if proc.returncode:
                failed.append(task.name)
            print(f"{'FAILED' if proc.returncode else 'finished'} {task.name}", flush=True)
    if failed:
        raise SystemExit(f"failed: {', '.join(failed)} (logs in {log_dir})")
