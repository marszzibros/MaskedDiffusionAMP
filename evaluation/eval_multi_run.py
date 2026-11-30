"""Sample from a checkpoint 3 times (configurable) and report the mean and variance of each evaluation metric.

    python evaluation/eval_multi_run.py --checkpoint_path output/<run>/model-final.ckpt
    python evaluation/eval_multi_run.py --checkpoint_path output/<run>/model-final.ckpt --num_samples 500 --seeds 0 1 2

Any extra sampling flags (e.g. --steps, --batch_size, --topo_eta, --chem_eta, --base_eta, --no_grammar_check,
--attn_backend, --species, --groups, --mic, --tokenizer, --order) are forwarded directly to `training.sample`.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from loading import load_samples                             # noqa: E402
from run import build_oracles, evaluate                      # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("validity", "uniqueness", "diversity", "quality")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint_path", required=True, help="path to trained checkpoint (.ckpt)")
    parser.add_argument("--num_samples", type=int, default=500, help="number of samples per run (default: 500)")
    parser.add_argument("--num_runs", type=int, default=3, help="number of sampling runs (default: 3)")
    parser.add_argument("--seeds", type=int, nargs="+", default=None,
                        help="explicit seeds per run (overrides --num_runs if provided; defaults to 0..num_runs-1)")
    parser.add_argument("--attn_backend", choices=("fa2", "sdpa", "auto"), default="auto",
                        help="attention kernel for sampling (default: auto, falls back to sdpa if flash-attn is absent)")
    parser.add_argument("--output_dir", default="results/multi_run",
                        help="directory to store generated CSVs for each run")
    args, sample_args = parser.parse_known_args()

    seeds = args.seeds if args.seeds is not None else list(range(args.num_runs))
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    oracles = build_oracles()
    run_scores = []

    for i, seed in enumerate(seeds, start=1):
        out_csv = out_dir / f"samples_run{i}_seed{seed}.csv"
        cmd = [
            sys.executable, "-m", "training.sample",
            "--checkpoint_path", args.checkpoint_path,
            "--num_samples", str(args.num_samples),
            "--seed", str(seed),
            "--attn_backend", args.attn_backend,
            "--output_file", str(out_csv),
            *sample_args,
        ]
        print(f"\n=== Run {i}/{len(seeds)} (seed={seed}, num_samples={args.num_samples}) ===")
        subprocess.run(cmd, cwd=ROOT, check=True)

        samples = load_samples(out_csv)
        scores = evaluate(samples, oracles=oracles)
        run_scores.append(scores)
        for m in METRICS:
            print(f"  {m:<12} {scores[m]:.4f}")

    print(f"\n=== Summary over {len(run_scores)} runs ({args.num_samples} samples/run) ===")
    print(f"  {'metric':<12} {'mean':>10} {'var':>12} {'std':>10}")
    for m in METRICS:
        vals = np.array([s[m] for s in run_scores], dtype=float)
        valid_vals = vals[~np.isnan(vals)]
        if len(valid_vals) == 0:
            mean = var = std = float("nan")
        else:
            mean = float(np.mean(valid_vals))
            var = float(np.var(valid_vals, ddof=1)) if len(valid_vals) > 1 else 0.0
            std = float(np.sqrt(var))
        print(f"  {m:<12} {mean:10.4f} {var:12.6f} {std:10.4f}")


if __name__ == "__main__":
    main()
