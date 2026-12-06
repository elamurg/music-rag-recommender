"""Significance testing for paired per-query metric values.

- paired_randomisation_test: two-sided paired sign-flip test on the mean difference.
  Exact (all 2^n sign flips) for n <= EXACT_MAX_N, otherwise Monte Carlo with a seed.
- bootstrap_ci: percentile bootstrap confidence interval for a mean.
- holm: Holm-Bonferroni adjusted p-values for a family of tests.

Everything is deterministic: random procedures take a seed (default 0).
"""

import itertools

import numpy as np

EXACT_MAX_N = 16  # 2^16 = 65,536 sign patterns, still fast


def paired_randomisation_test(
    a: list[float], b: list[float], n_resamples: int = 10_000, seed: int = 0
) -> float:
    """Two-sided p-value for H0: systems a and b are exchangeable on each query.

    Under H0 the sign of each per-query difference a_i - b_i is arbitrary, so we
    compare the observed |mean difference| with its distribution over random sign
    flips. The p-value counts flips at least as extreme as the observed one.
    """
    if len(a) != len(b):
        raise ValueError("a and b must have the same length (one value per query)")
    if not a:
        raise ValueError("need at least one pair")
    diffs = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    observed = abs(diffs.mean())
    tol = 1e-12  # treat floating-point ties as ties

    n = len(diffs)
    if n <= EXACT_MAX_N:
        signs = np.array(list(itertools.product((1.0, -1.0), repeat=n)))
        flipped = np.abs((signs * diffs).mean(axis=1))
        return float(np.mean(flipped >= observed - tol))

    rng = np.random.default_rng(seed)
    signs = rng.choice((1.0, -1.0), size=(n_resamples, n))
    flipped = np.abs((signs * diffs).mean(axis=1))
    # +1 in numerator and denominator: the observed assignment is one of the possibilities
    return float((np.sum(flipped >= observed - tol) + 1) / (n_resamples + 1))


def bootstrap_ci(
    values: list[float], alpha: float = 0.05, n_resamples: int = 10_000, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap (1 - alpha) confidence interval for the mean of values."""
    if not values:
        raise ValueError("need at least one value")
    x = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n_resamples, len(x)), replace=True).mean(axis=1)
    low, high = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(low), float(high)


def holm(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, returned in the input order.

    Sort ascending; the i-th smallest (0-based) is multiplied by (m - i); a running
    maximum keeps adjusted values non-decreasing; values are capped at 1.
    """
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, i in enumerate(order):
        running_max = max(running_max, (m - rank) * p_values[i])
        adjusted[i] = min(1.0, running_max)
    return adjusted
