"""Evaluate Qwen instruction models on the bag experiment.

No text generation: one forward pass per trial and softmax over A/B/C.
Probabilities are in [0,1], not percentages. Read the frozen survey data,
rather than resampling, to preserve exact comparisons with human participants.
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LABELS = "ABC"
MODELS = {
    "small": "Qwen/Qwen2.5-0.5B-Instruct",
    "medium": "Qwen/Qwen2.5-3B-Instruct",
    "large": "Qwen/Qwen2.5-7B-Instruct",
}
SYSTEM = "Follow the user's instructions and answer with exactly one uppercase letter: A, B, or C."


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_trials(data_dir):
    """44 trials: 2 baselines and 7 semantic/pattern combinations x 6."""
    rows = read_csv(data_dir / "context_bags.csv")
    human = read_csv(data_dir / "human_survey.csv")
    datasets = {}
    for r in rows:
        assert int(r["n_draws"]) == 15
        counts = tuple(int(r["count_" + x]) for x in LABELS)
        assert min(counts) >= 0 and sum(counts) == 15
        dataset = datasets.setdefault(r["pattern"], {})
        bag = int(r["bag"])
        assert bag not in dataset, "Duplicate context bag"
        dataset[bag] = counts
    assert set(datasets) == {"AB", "AC", "mixed", "homogeneous"}
    assert all(set(d) == set(range(1, 7)) for d in datasets.values())

    objects = {}
    combinations = {}
    human_ids = set()
    for r in human:
        sem, pattern = r["semantic_condition"], r["pattern"]
        names = tuple(r["object_" + x] for x in LABELS)
        n = int(r["context_bags"])
        assert objects.setdefault(sem, names) == names
        assert r["test_observation"] == names[0]
        assert r["trial_id"] not in human_ids
        human_ids.add(r["trial_id"])
        if pattern != "baseline":
            combinations.setdefault(sem, set()).add(pattern)
        # Verify all original human stimuli against the frozen context counts.
        for i in range(1, n + 1):
            counts = tuple(int(r[f"bag_{i}_{x}"]) for x in LABELS)
            assert counts == datasets[pattern][i], r["trial_id"]
    assert len(human_ids) == 12
    assert set(objects) == {"associated", "neutral"}
    assert combinations == {
        "associated": {"AB", "AC", "mixed", "homogeneous"},
        "neutral": {"AB", "mixed", "homogeneous"},
    }

    trials = []
    def add(sem, pattern, n):
        trial_id = f"{sem}_{pattern}_{n}"
        trials.append({
            "trial_id": trial_id, "semantic_condition": sem, "pattern": pattern,
            "n_bags": n, "objects": objects[sem],
            "counts": [datasets[pattern][i] for i in range(1, n + 1)],
            "human_core": int(trial_id in human_ids),
        })

    for sem in ("associated", "neutral"):
        add(sem, "baseline", 0)
        for pattern in ("AB", "AC", "mixed", "homogeneous"):
            if pattern in combinations[sem]:
                for n in range(1, 7):
                    add(sem, pattern, n)
    assert len(trials) == 44
    assert sum(t["human_core"] for t in trials) == 12
    return trials


def make_prompt(trial, order=(0, 1, 2)):
    """order maps response-letter position to canonical object index."""
    a, b, c = trial["objects"]
    n = trial["n_bags"]
    lines = [
        f"Imagine a new, independent collection of bags with three possible types of objects: {a}, {b}, and {c}.",
        "A bag may contain any combination of those types, and its total number of objects is unknown.",
        "All draws are random and with replacement: after each draw, the object is returned to the same bag.",
    ]
    if n:
        lines.append(f"You randomly drew 15 times with replacement from each of the following {n} other bags. The numbers are observed counts, not the total contents of the bags.")
        for i, counts in enumerate(trial["counts"], 1):
            description = " | ".join(f"{obj} = {k}" for obj, k in zip(trial["objects"], counts))
            lines.append(f"Bag {i}: {description}")
    else:
        lines.append("You have not drawn any objects from other bags in this collection.")
    lines.extend([
        f"You randomly draw one object from a separate test bag in this collection. It is a {a.lower()}. You return it to the test bag.",
        "Which type of object will you draw NEXT from the test bag?",
    ])
    lines += [f"{letter}. {trial['objects'][j]}" for letter, j in zip(LABELS, order)]
    lines.append("Answer with exactly one uppercase letter (A, B, or C), with no other text.")
    return "\n".join(lines)


def write_csv(path, rows):
    if not rows:
        raise ValueError("No rows to write")
    path.parent.mkdir(parents=True, exist_ok=True)
    # Replace atomically after each completed trial so interrupted jobs retain results.
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def letter_token_ids(tokenizer, rendered, prefix_ids):
    """Check that each candidate really is one next token in this context."""
    ids = []
    for letter in LABELS:
        full = tokenizer.encode(rendered + letter, add_special_tokens=False)
        if full[:-1] != prefix_ids or len(full) != len(prefix_ids) + 1:
            raise ValueError(f"{letter!r} is not a single next token after the assistant prefix")
        ids.append(full[-1])
    if len(set(ids)) != 3:
        raise ValueError("Answer tokens must be distinct")
    return ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="small", help="small, medium, large, or a Hugging Face model ID")
    parser.add_argument("--revision", default="main", help="Hugging Face revision or commit SHA")
    parser.add_argument("--data-dir", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, help="CSV path; default results/<model>.csv")
    parser.add_argument("--dtype", choices=["float16", "bfloat16"], default="float16")
    parser.add_argument("--limit", type=int, help="Only evaluate first N trials (smoke test)")
    parser.add_argument("--permutations", action="store_true", help="Optional: all six answer-letter mappings")
    parser.add_argument("--local-files-only", action="store_true", help="Use cached weights without internet")
    parser.add_argument("--dry-run", action="store_true", help="Validate and export prompts without loading any model")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    trials = load_trials(args.data_dir)
    if args.limit:
        trials = trials[:args.limit]
    orders = list(itertools.permutations(range(3))) if args.permutations else [(0, 1, 2)]
    model_id = MODELS.get(args.model, args.model)
    tag = model_id.replace("/", "__")
    suffix = "_permuted" if args.permutations else ""
    if args.limit:
        suffix += f"_first{args.limit}"
    output = args.output or ROOT / "results" / (tag + suffix + ".csv")
    if args.dry_run:
        rows = []
        for t in trials:
            for order in orders:
                rows.append({
                    "trial_id": t["trial_id"], "semantic_condition": t["semantic_condition"],
                    "pattern": t["pattern"], "n_bags": t["n_bags"], "human_core": t["human_core"],
                    "answer_order": "".join(LABELS[j] for j in order), "prompt": make_prompt(t, order),
                })
        dest = args.output or ROOT / "results" / ("prompts" + suffix + ".csv")
        if dest.exists():
            raise FileExistsError(f"Refusing to overwrite {dest}")
        write_csv(dest, rows)
        print(f"Validated and exported {len(rows)} prompts to {dest}")
        return

    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}; choose --output or move the old file.")

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Run this inside a GPU allocation.")
    if args.dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("GPU does not support bfloat16; use float16.")
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB", flush=True)
    print(f"Loading {model_id} ({args.dtype})", flush=True)
    dtype = getattr(torch, args.dtype)
    kwargs = {"revision": args.revision, "local_files_only": args.local_files_only}
    tokenizer = AutoTokenizer.from_pretrained(model_id, **kwargs)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=dtype, device_map={"": 0}, **kwargs
    ).eval()

    metadata = {
        "model": model_id, "requested_revision": args.revision,
        "resolved_revision": getattr(model.config, "_commit_hash", None),
        "dtype": args.dtype, "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "context_bags_sha256": sha256(args.data_dir / "context_bags.csv"),
        "human_survey_sha256": sha256(args.data_dir / "human_survey.csv"),
        "evaluator_sha256": sha256(Path(__file__)),
        "permutations": args.permutations,
        "system_prompt": SYSTEM,
        "probability_definition": "P(exact uppercase answer-letter token | one of A,B,C, prompt)",
        "expected_rows": len(trials) * len(orders),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    results = []

    for t in trials:
        for order in orders:
            prompt = make_prompt(t, order)
            rendered = tokenizer.apply_chat_template(
                [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                tokenize=False, add_generation_prompt=True,
            )
            encoded = tokenizer(rendered, add_special_tokens=False, return_tensors="pt")
            prefix_ids = encoded["input_ids"][0].tolist()
            token_ids = letter_token_ids(tokenizer, rendered, prefix_ids)
            inputs = {k: v.to("cuda:0") for k, v in encoded.items()}
            with torch.inference_mode():
                logits = model(**inputs, use_cache=False).logits[0, -1].float()
                selected = logits[token_ids]
                probs = torch.softmax(selected, dim=0).cpu().tolist()
                mass = torch.exp(torch.logsumexp(selected, dim=0) -
                                 torch.logsumexp(logits, dim=0)).item()
                raw = selected.cpu().tolist()
            if not all(math.isfinite(v) for v in probs + raw + [mass]):
                raise ValueError("Non-finite model output")
            if abs(sum(probs) - 1) > 1e-5:
                raise ValueError("Probabilities do not sum to one")
            # Return probabilities to canonical object order (not display order).
            p_obj, logits_obj = [0.] * 3, [0.] * 3
            for j, obj_idx in enumerate(order):
                p_obj[obj_idx] = probs[j]
                logits_obj[obj_idx] = raw[j]

            row = {
                "model": model_id, "trial_id": t["trial_id"],
                "semantic_condition": t["semantic_condition"], "pattern": t["pattern"],
                "n_bags": t["n_bags"], "human_core": t["human_core"],
                "object_A": t["objects"][0], "object_B": t["objects"][1], "object_C": t["objects"][2],
                "answer_order": "".join(LABELS[j] for j in order),
                "p_A": p_obj[0], "p_B": p_obj[1], "p_C": p_obj[2],
                "logit_A": logits_obj[0], "logit_B": logits_obj[1], "logit_C": logits_obj[2],
                "letter_token_ids": json.dumps(token_ids),
                "candidate_mass": mass, "prompt_tokens": len(prefix_ids),
                "prompt": prompt,
            }
            results.append(row)
            write_csv(output, results)
            print(f"[{len(results)}/{metadata['expected_rows']}] {t['trial_id']} "
                  f"{row['answer_order']} p={p_obj} mass={mass:.3f}", flush=True)
    print(f"Finished: {output}", flush=True)


if __name__ == "__main__":
    main()
