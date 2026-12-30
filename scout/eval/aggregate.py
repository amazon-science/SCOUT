# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Cross-run results table and significance tests of the paper (Appendix B.3, Eq. 5-11).

Each method is given as ``NAME=RUN_DIR,RUN_DIR,...`` (one directory per training run, holding ``<bench>.json`` from
``scout.eval.score``). Prints per-run mean ± SEM, cross-run mean ± SD and the macro-average; for every method other
than ``--baseline``, one-sided p-values from a random-effects test per benchmark and a Welch t-test on the average.
As in the paper, the tests use the per-benchmark run values as printed (two decimals).

    python -m scout.eval.aggregate --baseline OPD --method OPD=o1,o2,o3 --method SCOUT=s1,s2,s3
"""

import argparse
import json
import os

import numpy as np
from scipy import stats

MATH_BENCHES = "aime2024,aime2025,amc23,hmmt,olympiadbench,math500"


def load(run_dirs: list[str], benches: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Run x benchmark arrays of accuracies ``y`` and within-evaluation SEMs ``e``, in points."""
    scores = [[json.load(open(os.path.join(d, f"{b}.json"))) for b in benches] for d in run_dirs]
    y = np.array([[s["avg_at_n"] for s in run] for run in scores])
    e = np.array([[s["sem"] for s in run] for run in scores])
    return 100 * y, 100 * e


def as_printed(x: np.ndarray) -> np.ndarray:
    return np.array([[float(f"{v:.2f}") for v in row] for row in x])


def mean_variance(y: np.ndarray, e: np.ndarray) -> np.ndarray:
    """Variance of the cross-run mean with between-run variance ``tau^2`` (Eq. 6-7)."""
    r = len(y)
    tau2 = np.maximum(0.0, y.var(axis=0, ddof=1) - (e**2).mean(axis=0))
    return tau2 / r + (e**2).sum(axis=0) / r**2


def random_effects_test(y: np.ndarray, e: np.ndarray, y0: np.ndarray, e0: np.ndarray) -> np.ndarray:
    """Per-benchmark one-sided p-values for mean(y) > mean(y0), Eq. 6-8.

    As in the paper's tables, ``z`` is referred to a Student t whose degrees of freedom are the Welch–Satterthwaite
    combination of the two variances of Eq. 7 (Eq. 8 as printed uses the normal distribution).
    """
    v, v0 = mean_variance(y, e), mean_variance(y0, e0)
    z = (y.mean(axis=0) - y0.mean(axis=0)) / np.sqrt(v + v0)
    df = (v + v0) ** 2 / (v**2 / (len(y) - 1) + v0**2 / (len(y0) - 1))
    return stats.t.sf(z, df)


def welch_test(m: np.ndarray, m0: np.ndarray) -> float:
    """One-sided Welch t-test p-value for mean(m) > mean(m0) on run-level macro-averages (Eq. 9-11)."""
    return float(stats.ttest_ind(m, m0, equal_var=False, alternative="greater").pvalue)


def cell(x: float, pm: float | None = None) -> str:
    return f"{x:.2f}" + ("" if pm is None else f" ± {pm:.2f}")


def table(methods: dict[str, list[str]], benches: list[str], baseline: str | None) -> list[list[str]]:
    data = {name: load(dirs, benches) for name, dirs in methods.items()}
    rows = [["Method", "Run", *benches, "Avg."]]
    for name, (y, e) in data.items():
        macro = y.mean(axis=1)
        for r in range(len(y)):
            rows.append([name, f"Run {r + 1}", *map(cell, y[r], e[r]), cell(macro[r])])
        if len(y) < 2:
            continue
        sd = y.std(axis=0, ddof=1)
        rows.append([name, "Mean", *map(cell, y.mean(axis=0), sd), cell(macro.mean(), macro.std(ddof=1))])
        if baseline and name != baseline:
            y1, e1, y0, e0 = map(as_printed, (y, e, *data[baseline]))
            p = [*random_effects_test(y1, e1, y0, e0), welch_test(y1.mean(axis=1), y0.mean(axis=1))]
            rows.append([name, f"p vs. {baseline}", *(f"{v:#.3g}" for v in p)])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", action="append", required=True, metavar="NAME=RUN_DIR,...")
    parser.add_argument("--baseline", help="method the p-values are computed against")
    parser.add_argument("--benches", default=MATH_BENCHES, help="comma-separated; code: lcb_v5,humaneval_plus,mbpp")
    args = parser.parse_args()

    methods = {}
    for spec in args.method:
        name, dirs = spec.split("=", 1)
        methods[name] = dirs.split(",")
    if args.baseline and len(methods.get(args.baseline, [])) < 2:
        parser.error("--baseline must name a --method with at least two runs")
    rows = table(methods, args.benches.split(","), args.baseline)
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    for row in rows:
        print("  ".join(c.ljust(w) for c, w in zip(row, widths, strict=True)))


if __name__ == "__main__":
    main()
