"""Pair (co-occurrence) extension of the Kemp et al. (2007) model.

Top-level hypothesis h = (structure, alpha, q, pi):

  structure in {AB, AC, BC, none}
      "XY": two kinds of bags. Pair bags are mostly X and Y (in equal amounts);
            singleton bags are mostly the third object Z.
      "none": the basic Kemp model (one kind of bag, free average beta).
  q   : strength, the share of a bag taken up by its dominant objects
          pair bag      beta = (q/2, q/2, 1-q)        on (X, Y, Z)
          singleton bag beta = ((1-q)/2, (1-q)/2, q)  on (X, Y, Z)
  pi  : probability that any bag in the collection is a pair bag
  alpha: how closely each bag follows its type's average (shared by both types)

Generative story, given h:
    type_i  ~ Bernoulli(pi)                    # pair or singleton, for every bag
    theta_i ~ Dirichlet(alpha * beta^(type_i))
    y_i     ~ Multinomial(n_i, theta_i)

Every hypothesis is stored as two bag types plus log weights. "none" uses two
identical types with weights 0.5/0.5, which is exactly one type, so the basic
model is a special case and one set of functions handles all structures.
"""
from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

from . import grids
from .likelihood import log_dm, predictive_given_h

# (X, Y, Z) object indices: X and Y form the pair, Z is the singleton.
STRUCTURES = {"AB": (0, 1, 2), "AC": (0, 2, 1), "BC": (1, 2, 0), "none": None}

DEFAULT_CONFIG = dict(n_alpha=40, alpha_lo=0.05, alpha_hi=200.0, alpha_rate=1.0,
                      beta_resolution=50,
                      q_values=[round(v, 4) for v in np.linspace(0.70, 0.97, 10)],
                      pi_values=[0.2, 0.35, 0.5, 0.65, 0.8])


@dataclass
class PairHypotheses:
    alpha: np.ndarray      # (H,)
    betas: np.ndarray      # (H, 2, 3)  type 0 = pair bag, type 1 = singleton bag
    log_pi: np.ndarray     # (H, 2)     log P(bag type)
    structure: np.ndarray  # (H,)       "AB", "AC", "BC" or "none"
    q: np.ndarray          # (H,)       NaN for "none"
    pi: np.ndarray         # (H,)       NaN for "none"
    log_prior: np.ndarray  # (H,)       normalized over all H


def type_betas(structure, q):
    """Average proportions of the (pair, singleton) bag types. Shape (2, 3)."""
    x, y, z = STRUCTURES[structure]
    pair, single = np.empty(3), np.empty(3)
    pair[[x, y]], pair[z] = q / 2, 1 - q
    single[[x, y]], single[z] = (1 - q) / 2, q
    return np.stack([pair, single])


def build_hypotheses(n_alpha=40, alpha_lo=0.05, alpha_hi=200.0, alpha_rate=1.0,
                     beta_resolution=50, q_values=None, pi_values=None):
    """All hypotheses across the four structures, each structure with prior 1/4.

    The prior is normalized *within* each structure before adding log(1/4), so a
    structure with more grid points does not get more prior mass.
    """
    q_values = np.asarray(q_values or DEFAULT_CONFIG["q_values"], dtype=float)
    pi_values = np.asarray(pi_values or DEFAULT_CONFIG["pi_values"], dtype=float)
    assert np.all((q_values > 2 / 3) & (q_values < 1)), "q must be in (2/3, 1)"
    assert np.all((pi_values > 0) & (pi_values < 1)), "pi must be in (0, 1)"
    alphas = grids.alpha_grid(n_alpha, alpha_lo, alpha_hi)
    lp_alpha = grids.log_prior_alpha(alphas, alpha_rate)
    log_struct = np.log(1 / len(STRUCTURES))
    parts = []

    for s in ("AB", "AC", "BC"):
        # Grid alpha x q x pi; uniform prior over q and pi.
        A, Q, P = (g.ravel() for g in np.meshgrid(alphas, q_values, pi_values, indexing="ij"))
        lp = np.repeat(lp_alpha, len(q_values) * len(pi_values))
        lp = lp - logsumexp(lp) + log_struct
        parts.append(dict(alpha=A, betas=np.stack([type_betas(s, q) for q in Q]),
                          log_pi=np.log(np.stack([P, 1 - P], axis=1)),
                          structure=np.full(len(A), s), q=Q, pi=P, log_prior=lp))

    # "none": the basic model's alpha x beta grid, as two identical types.
    betas = grids.simplex_grid(beta_resolution)
    A = np.repeat(alphas, len(betas))
    B = np.tile(betas, (len(alphas), 1))
    lp = (np.repeat(lp_alpha, len(betas))
          + np.tile(grids.log_prior_beta(betas), len(alphas)))
    lp = lp - logsumexp(lp) + log_struct
    parts.append(dict(alpha=A, betas=np.stack([B, B], axis=1),
                      log_pi=np.full((len(A), 2), np.log(0.5)),
                      structure=np.full(len(A), "none"),
                      q=np.full(len(A), np.nan), pi=np.full(len(A), np.nan),
                      log_prior=lp))

    merged = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    return PairHypotheses(**merged)


def _type_logliks(counts, hyps):
    """log pi_j + log P(counts | alpha, beta^(j)) for both types. Shape (H, 2)."""
    return np.stack([hyps.log_pi[:, j] + log_dm(counts, hyps.alpha, hyps.betas[:, j])
                     for j in range(2)], axis=1)


def bag_loglik(counts, hyps):
    """log P(counts | h), summing over the bag's unknown type. Shape (H,).

        P(y | h) = pi * P(y | alpha, beta_pair) + (1 - pi) * P(y | alpha, beta_single)
    """
    return logsumexp(_type_logliks(counts, hyps), axis=1)


def test_type_posterior(test_counts, hyps):
    """P(test bag is type j | test draws, h). Shape (H, 2), rows sum to 1.

    Given h, bag types are independent draws with probability pi, so the context
    bags affect the test bag's type only through the posterior over pi (and the
    rest of h), which predict() already handles.
    """
    lt = _type_logliks(test_counts, hyps)
    return np.exp(lt - logsumexp(lt, axis=1, keepdims=True))


def posterior(context_counts, test_counts, hyps):
    """Normalized log P(h | context bags, test draws). Shape (H,)."""
    log_post = hyps.log_prior + bag_loglik(test_counts, hyps)
    for counts in np.asarray(context_counts):
        log_post = log_post + bag_loglik(counts, hyps)
    return log_post - logsumexp(log_post)


def predict(context_counts, test_counts, hyps):
    """Posterior predictive for the next draw from the test bag.

    Returns a dict with p (3,), posterior probability of each structure,
    posterior mean alpha, and posterior means of q and pi given that some
    pairing structure (AB/AC/BC) is true.
    """
    w = np.exp(posterior(context_counts, test_counts, hyps))
    r = test_type_posterior(test_counts, hyps)                  # (H, 2)
    pred_h = sum(r[:, [j]] * predictive_given_h(hyps.alpha, hyps.betas[:, j], test_counts)
                 for j in range(2))                              # (H, 3)
    out = dict(p=w @ pred_h, alpha_mean=float(w @ hyps.alpha))
    for s in STRUCTURES:
        out[f"post_{s}"] = float(w[hyps.structure == s].sum())
    pair = hyps.structure != "none"
    wp = w[pair]
    out["q_mean_given_pair"] = float(wp @ hyps.q[pair] / wp.sum())
    out["pi_mean_given_pair"] = float(wp @ hyps.pi[pair] / wp.sum())
    return out
