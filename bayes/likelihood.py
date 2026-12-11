"""Dirichlet-multinomial math shared by all models.

Generative story for one bag i, given a hypothesis (alpha, beta):
    theta_i ~ Dirichlet(alpha * beta)          # the bag's hidden proportions
    y_i     ~ Multinomial(n_i, theta_i)        # the observed counts
Integrating out theta_i gives a closed form, so we never sample theta.
All functions are vectorized over H hypotheses: alpha has shape (H,),
beta has shape (H, 3).
"""
import numpy as np
from scipy.special import gammaln


def log_dm(counts, alpha, beta):
    """log P(counts | alpha, beta) for one bag, for every hypothesis. Shape (H,).

        P(y | alpha, beta) ∝ Γ(α) / Γ(α + n) * Π_k Γ(α β_k + y_k) / Γ(α β_k)

    The multinomial coefficient n! / Π_k y_k! is omitted: it does not depend on
    the hypothesis, so it cancels when the posterior is normalized.
    """
    counts = np.asarray(counts, dtype=float)
    alpha = np.asarray(alpha, dtype=float)
    a = alpha[:, None] * beta                      # pseudo-counts α β_k, shape (H, 3)
    n = counts.sum()
    return (gammaln(alpha) - gammaln(alpha + n)
            + np.sum(gammaln(a + counts) - gammaln(a), axis=1))


def log_lik_bags(count_matrix, alpha, beta):
    """Sum of log_dm over independent bags. count_matrix has shape (n_bags, 3).

    Zero bags gives zeros (no evidence).
    """
    total = np.zeros(len(alpha))
    for counts in np.asarray(count_matrix):
        total += log_dm(counts, alpha, beta)
    return total


def predictive_given_h(alpha, beta, test_counts):
    """P(next draw = k | test-bag counts, alpha, beta) for every hypothesis. Shape (H, 3).

        (α β_k + c_k) / (α + m)
    where c_k are the counts already seen in the test bag and m = Σ_k c_k.
    """
    c = np.asarray(test_counts, dtype=float)
    alpha = np.asarray(alpha, dtype=float)
    return (alpha[:, None] * beta + c) / (alpha + c.sum())[:, None]
