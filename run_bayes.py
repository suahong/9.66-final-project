"""Run the hierarchical Bayesian models on the 44 LLM trials.

Writes results/bayes_basic.csv in the same format as the LLM results
(one row per trial, p_A/p_B/p_C in 0-1, canonical object order with
A = the object drawn from the test bag) plus a JSON metadata sidecar.

    python run_bayes.py --model basic
    python run_bayes.py --model basic --beta-resolution 100 --n-alpha 80 --output results/bayes_basic_fine.csv
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import scipy

from bayes import basic_model
from bayes.trials import ROOT, TEST_COUNTS, context_counts, load_trials

SHARED_COLUMNS = ["model", "trial_id", "semantic_condition", "pattern", "n_bags",
                  "human_core", "object_A", "object_B", "object_C",
                  "p_A", "p_B", "p_C"]


def to_row(trial, pred, model_name):
    """One output row: shared columns first, model-specific extras after."""
    a, b, c = trial["objects"]
    row = dict(model=model_name, trial_id=trial["trial_id"],
               semantic_condition=trial["semantic_condition"],
               pattern=trial["pattern"], n_bags=trial["n_bags"],
               human_core=trial["human_core"],
               object_A=a, object_B=b, object_C=c,
               p_A=pred["p"][0], p_B=pred["p"][1], p_C=pred["p"][2],
               alpha_mean=pred["alpha_mean"])
    for k, label in enumerate("ABC"):
        row[f"beta_mean_{label}"] = pred["beta_mean"][k]
    return row


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_metadata(path, model_name, config, data_dir, n_hypotheses):
    meta = dict(model=model_name, config=config, n_hypotheses=n_hypotheses,
                test_counts=TEST_COUNTS.tolist(),
                context_bags_sha256=hashlib.sha256(
                    (data_dir / "context_bags.csv").read_bytes()).hexdigest(),
                numpy_version=np.__version__, scipy_version=scipy.__version__)
    path.write_text(json.dumps(meta, indent=2) + "\n")


def run_basic(args):
    config = dict(n_alpha=args.n_alpha, alpha_lo=args.alpha_lo, alpha_hi=args.alpha_hi,
                  alpha_rate=args.alpha_rate, beta_resolution=args.beta_resolution)
    hyps = basic_model.build_hypotheses(**config)
    trials = load_trials(args.data_dir)
    rows = [to_row(t, basic_model.predict(context_counts(t), TEST_COUNTS, hyps), "bayes_basic")
            for t in trials]
    for r in rows:
        assert abs(r["p_A"] + r["p_B"] + r["p_C"] - 1) < 1e-9, r["trial_id"]
    output = args.output or ROOT / "results" / "bayes_basic.csv"
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"{output} exists; pass --overwrite or choose --output")
    write_csv(output, rows)
    write_metadata(output.with_suffix(".json"), "bayes_basic", config,
                   args.data_dir, len(hyps.alpha))
    print(f"Wrote {len(rows)} rows ({len(hyps.alpha)} hypotheses) to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["basic", "pairs"], default="basic")
    parser.add_argument("--data-dir", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, help="CSV path; default results/bayes_<model>.csv")
    parser.add_argument("--overwrite", action="store_true")
    d = basic_model.DEFAULT_CONFIG
    parser.add_argument("--n-alpha", type=int, default=d["n_alpha"])
    parser.add_argument("--alpha-lo", type=float, default=d["alpha_lo"])
    parser.add_argument("--alpha-hi", type=float, default=d["alpha_hi"])
    parser.add_argument("--alpha-rate", type=float, default=d["alpha_rate"],
                        help="rate of the Exponential prior on alpha")
    parser.add_argument("--beta-resolution", type=int, default=d["beta_resolution"],
                        help="beta grid step = 1/resolution")
    args = parser.parse_args()
    if args.model == "basic":
        run_basic(args)
    else:
        raise NotImplementedError("Pair model not implemented yet (bayes/pair_model.py).")


if __name__ == "__main__":
    main()
