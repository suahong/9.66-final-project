"""Which conditions the Bayesian models predict.

We reuse run_llm.load_trials() so the Bayesian trials are guaranteed to be
identical to the LLM trials: same 44 trial IDs, same context counts, same
human_core flags. (run_llm imports torch only inside main(), so importing it
here is cheap and needs no GPU.)
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from run_llm import LABELS, load_trials as _load_llm_trials  # noqa: E402

# One object drawn from the test bag, and it was object A (canonical order A, B, C).
TEST_COUNTS = np.array([1, 0, 0])


def load_trials(data_dir=ROOT):
    """Return the 44 trial dicts used by the LLM experiment.

    Each dict has: trial_id, semantic_condition, pattern, n_bags,
    objects (A, B, C names), counts (list of n_bags (A, B, C) tuples), human_core.
    """
    return _load_llm_trials(Path(data_dir))


def context_counts(trial):
    """Context-bag counts for one trial as an integer array of shape (n_bags, 3).

    Baseline trials (0 context bags) return an empty (0, 3) array.
    """
    return np.asarray(trial["counts"], dtype=int).reshape(-1, len(LABELS))
