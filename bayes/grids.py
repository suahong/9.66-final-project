"""Hypothesis grids and priors for grid (exact) enumeration.

A hypothesis in the basic model is one pair (alpha, beta):
  alpha > 0  : how similar each bag is to the average (small = pure bags)
  beta       : the average proportions of (A, B, C) across bags, sums to 1
"""
import itertools

import numpy as np


def alpha_grid(n=40, lo=0.05, hi=200.0):
    """n log-spaced alpha values between lo and hi."""
    return np.geomspace(lo, hi, n)


def log_prior_alpha(alphas, rate=1.0):
    """Log prior weight of each alpha grid point under alpha ~ Exponential(rate).

    Kemp et al. (2007) use Exponential(1). Because the grid is log-spaced, each
    point stands for an interval whose width grows with alpha, so we multiply the
    density by alpha (i.e. add log(alpha)). Unnormalized: normalization happens
    later when we normalize the posterior.
    """
    alphas = np.asarray(alphas, dtype=float)
    return np.log(rate) - rate * alphas + np.log(alphas)


def simplex_grid(resolution=50):
    """All beta = (i, j, k) / resolution with i + j + k = resolution and i, j, k >= 1.

    Points exactly on the edge of the triangle (some beta_k = 0) are excluded,
    because Gamma(alpha * 0) is undefined. The smallest component is therefore
    1 / resolution (0.02 for the default).
    Returns an array of shape (K, 3).
    """
    pts = [(i, j, resolution - i - j)
           for i, j in itertools.product(range(1, resolution), repeat=2)
           if resolution - i - j >= 1]
    return np.array(pts, dtype=float) / resolution


def log_prior_beta(betas, concentration=(1.0, 1.0, 1.0)):
    """Log Dirichlet(concentration) density at each beta (unnormalized).

    Kemp et al. use Dirichlet(1, 1, 1), which is uniform over the triangle,
    so every grid point gets the same weight (all zeros here).
    """
    c = np.asarray(concentration, dtype=float)
    return np.sum((c - 1.0) * np.log(betas), axis=1)
