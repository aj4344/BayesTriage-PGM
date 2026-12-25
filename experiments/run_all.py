"""Reproduce every result, figure and generated table.

    python experiments/run_all.py            # everything; replays LLM transcripts if they exist
    python experiments/run_all.py --llm      # also collect missing LLM transcripts (costs money)
    python experiments/run_all.py --render   # figures and tables only, from the files in results/

The study on real visits needs the CDC file (python experiments/download_nhamcs.py). Without it that study is
skipped, and its committed results are used for the figures and tables.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # parallelism is across seeds

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import benchmark
import download_nhamcs
import noise
import plots
import realstudy
import render
import safety

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
TRANSCRIPTS = RESULTS / "llm_transcripts.jsonl"
REAL = RESULTS / "real"


def stats(rows) -> dict:
    """{'mean', 'std', 'n'} of a list of scalars or equal-shape arrays (sample std)."""
    a = np.array(rows, float)
    std = a.std(0, ddof=1) if len(a) > 1 else np.zeros(a.shape[1:])
    return {"mean": np.round(a.mean(0), 6).tolist(), "std": np.round(std, 6).tolist(), "n": len(a)}


def aggregate(runs: list):
    """Merge a list of identically keyed nested dicts into the same tree with stats at the leaves."""
    if isinstance(runs[0], dict):
        return {str(k): aggregate([r[k] for r in runs]) for k in runs[0]}
    if isinstance(runs[0], list) and isinstance(runs[0][0], dict):  # repeated draws within a world
        return aggregate([x for r in runs for x in r])
    return stats(runs)


def paired(runs, world, metric, turn) -> dict:
    """Per-seed difference, EIG minus each other policy, on the same patients."""
    return {k: stats([r[world]["eig"][metric][turn] - r[world][k][metric][turn] for r in runs])
            for k in runs[0][world] if k not in ("eig", "all_findings")}


def compute(seeds: int, workers: int, client) -> dict:
    with ProcessPoolExecutor(workers) as pool:
        # Longest jobs first. Both maps are submitted before either is consumed.
        a, b = pool.map(benchmark.interview_seed, range(seeds)), pool.map(safety.world_run, range(seeds))
        check = pool.submit(benchmark.checks)
        interviews, worlds, check = list(a), list(b), check.result()
    beta = np.concatenate([w.pop("beta") for w in worlds])
    k = safety.cp.conformal_rank(safety.N_BETA, safety.ALPHA)
    from scipy import stats as sps
    law = sps.beta(k, safety.N_BETA + 1 - k)
    np.savetxt(RESULTS / "beta_law_coverage.csv", beta, fmt="%.6f", header="coverage", comments="")
    comparison = benchmark.llm_comparison(TRANSCRIPTS, client)
    return {
        "config": {"seeds": seeds, "patients_per_seed": benchmark.N_PATIENTS, "turns": benchmark.TURNS,
                   "budgets": benchmark.BUDGETS, "sigma_world": benchmark.SIGMA, "alpha": safety.ALPHA,
                   "n_cal": safety.N_CAL, "conformal_budget": safety.BUDGET, "n_beta": safety.N_BETA,
                   "calibration_draws": seeds * safety.POOL // safety.N_CAL,
                   "mean_field_policy_patients": benchmark.N_MEAN_FIELD_POLICY, "n_test": safety.N_TEST},
        "checks": check,
        "interview": aggregate([{w: r[w] for w in ("matched", "misspecified")} for r in interviews]),
        "paired_eig_minus_other": {
            w: {f"{m}@{t}": paired(interviews, w, m, t) for m in ("triage_accuracy", "entropy_bits")
                for t in benchmark.BUDGETS} for w in ("matched", "misspecified")},
        "mean_field_policy": aggregate([r["mean_field_policy"] for r in interviews]),
        "variational": aggregate([r["variational"] for r in interviews]),
        "conformal": aggregate(worlds),
        "beta_law": {"k": k, "n": safety.N_BETA, "empirical": stats(beta), "theory_mean": float(law.mean()),
                     "theory_std": float(law.std()), "ks_statistic": float(sps.kstest(beta, law.cdf).statistic),
                     "ks_pvalue": float(sps.kstest(beta, law.cdf).pvalue)},
        "llm": {"status": "run" if comparison else "not_run", "patients": benchmark.N_LLM, "policies": comparison},
    }


def compute_noise(seeds: int, workers: int) -> dict:
    with ProcessPoolExecutor(workers) as pool:
        runs = aggregate(list(pool.map(noise.noise_seed, range(seeds))))
    return {"config": {"seeds": seeds, "patients_per_seed": benchmark.N_PATIENTS, "flip": noise.FLIP}, "results": runs}


def compute_real(splits: int, workers: int) -> None:
    if not realstudy.D.DATA_FILE.exists():
        print(f"REAL-VISIT STUDY SKIPPED: {realstudy.D.DATA_FILE.relative_to(ROOT)} is not there. "
              "Run `python experiments/download_nhamcs.py` first.")
        return
    download_nhamcs.main()  # checks the counts again and rewrites data_checks.json
    start = time.time()
    realstudy.compute(REAL, splits, workers)
    print(f"wrote {(REAL / 'summary.json').relative_to(ROOT)} in {time.time() - start:.0f}s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--splits", type=int, default=realstudy.SPLITS, help="hospital splits of the real-visit study")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--llm", action="store_true", help="collect missing Claude transcripts (needs credentials)")
    ap.add_argument("--render", action="store_true", help="rebuild figures and tables from summary.json only")
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    path, start = RESULTS / "summary.json", time.time()
    if not args.render:
        client = None
        if args.llm:
            import anthropic
            client = anthropic.Anthropic()
        path.write_text(json.dumps(compute(args.seeds, args.workers, client), indent=1) + "\n")
        print(f"wrote {path.relative_to(ROOT)} in {time.time() - start:.0f}s")
        (RESULTS / "noise.json").write_text(json.dumps(compute_noise(args.seeds, args.workers), indent=1) + "\n")
        compute_real(args.splits, args.workers)
    summary = json.loads(path.read_text())
    noisy = json.loads((RESULTS / "noise.json").read_text())
    real = json.loads((REAL / "summary.json").read_text())
    checked = json.loads((REAL / "data_checks.json").read_text())
    plots.make_all(summary, np.loadtxt(RESULTS / "beta_law_coverage.csv", skiprows=1), ROOT / "figures", real, noisy)
    render.make_all(summary, noisy, real, checked, ROOT)
    if summary["llm"]["status"] == "not_run":
        print("LLM interviewer: NOT RUN (no transcripts). Use --llm with credentials to collect them.")


if __name__ == "__main__":
    main()
