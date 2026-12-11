"""Kemp, Perfors & Tenenbaum (2007) hierarchical Bayesian model.

One overhypothesis for all bags: a single alpha (uniformity) and a single
beta (average proportions). Computed exactly by enumerating a grid of
(alpha, beta) hypotheses.

    alpha   ~ Exponential(1)
    beta    ~ Dirichlet(1, 1, 1)
    theta_i ~ Dirichlet(alpha * beta)   for each bag (context bags and test bag)
    y_i     ~ Multinomial(n_i, theta_i)
"""
from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

from . import grids
from .likelihood import log_dm, log_lik_bags, predictive_given_h


@dataclass
class Hypotheses:
    alpha: np.ndarray      # (H,)
    beta: np.ndarray       # (H, 3)
    log_prior: np.ndarray  # (H,), normalized


DEFAULT_CONFIG = dict(n_alpha=40, alpha_lo=0.05, alpha_hi=200.0,
                      alpha_rate=1.0, beta_resolution=50)


def build_hypotheses(n_alpha=40, alpha_lo=0.05, alpha_hi=200.0,
                     alpha_rate=1.0, beta_resolution=50):
    """Every (alpha, beta) combination on the grid, flattened to length H."""
    alphas = grids.alpha_grid(n_alpha, alpha_lo, alpha_hi)
    betas = grids.simplex_grid(beta_resolution)
    # Cartesian product: alpha varies slowest.
    alpha = np.repeat(alphas, len(betas))
    beta = np.tile(betas, (len(alphas), 1))
    log_prior = (np.repeat(grids.log_prior_alpha(alphas, alpha_rate), len(betas))
                 + np.tile(grids.log_prior_beta(betas), len(alphas)))
    log_prior -= logsumexp(log_prior)
    return Hypotheses(alpha=alpha, beta=beta, log_prior=log_prior)


def posterior(context_counts, test_counts, hyps):
    """Normalized log P(h | context bags, test-bag observation). Shape (H,).

    log prior + Σ_i log P(y_i | h) over context bags + log P(test obs | h).
    For a single test draw of A, the last term equals log beta_A.
    """
    log_post = (hyps.log_prior
                + log_lik_bags(context_counts, hyps.alpha, hyps.beta)
                + log_dm(test_counts, hyps.alpha, hyps.beta))
    return log_post - logsumexp(log_post)


def predict(context_counts, test_counts, hyps):
    """Posterior predictive for the next draw from the test bag.

    Returns a dict with:
      p          : array (3,), P(next = A, B, C), sums to 1
      alpha_mean : posterior mean of alpha
      beta_mean  : array (3,), posterior mean of beta
    """
    w = np.exp(posterior(context_counts, test_counts, hyps))  # weights, sum to 1
    p = w @ predictive_given_h(hyps.alpha, hyps.beta, test_counts)
    return dict(p=p, alpha_mean=float(w @ hyps.alpha), beta_mean=w @ hyps.beta)
