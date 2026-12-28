"""Vectorized primitives for batch sequence generation.

These helpers replace the per-position ``rng.choice(..., p=...)`` loop and the
nested ``''.join`` comprehension that previously dominated the cost of drawing
sequences from a tilted distribution. Given the per-position tilted
probabilities (already computed from the converged tilt), generation reduces to:

one ``rng.random((n, L))`` draw plus an inverse-CDF lookup, fully vectorized,
so the per-object cost is comparable to ``rng.integers`` random generation.
Turning the resulting index matrix into strings is
:meth:`fujisampler._factors.FactorSet.strings`.
"""

import numpy as np


def draw_indices(probs, n, rng):
    """Draw ``n`` integer-encoded sequences from per-position probabilities.

    Inverse-CDF sampling on the whole ``(n, L)`` matrix at once: a single
    uniform draw is mapped through each position's cumulative distribution.

    Parameters
    ----------
    probs : ndarray, shape (L, C)
        Per-factor level probabilities (rows sum to 1). A level that is not
        in the model has probability 0, which gives it a zero-width interval
        in the cumulative distribution, so it is never drawn.
    n : int
        Number of sequences to draw.
    rng : numpy.random.Generator

    Returns
    -------
    indices : ndarray, shape (n, L), dtype int
        Level index at each factor, for each drawn object.
    """
    probs = np.asarray(probs, dtype=float)
    L, C = probs.shape
    cdf = np.cumsum(probs, axis=1)        # (L, C)
    # Pin the cumulative distribution to exactly 1 from the last level with
    # any probability onward. This guards against floating-point drift past
    # 1, and it keeps a trailing run of zero-probability levels (the padding
    # of a factor with fewer levels than Cmax) from ever being drawn, which
    # `cdf[:, -1] = 1.0` alone would not do.
    tail = cdf[:, -1:] - cdf              # probability strictly after each c
    cdf = np.where(tail <= 0.0, 1.0, cdf)
    u = rng.random((n, L))               # one draw of all uniforms
    # Per-factor inverse-CDF via searchsorted. Looping over the C-1 internal
    # breakpoints keeps memory at O(nL) rather than the O(nLC) of a 3-D
    # broadcast, and is faster for the C values used in practice.
    indices = np.zeros((n, L), dtype=np.intp)
    for c in range(1, C):
        indices += u >= cdf[:, c - 1]
    return indices


def trait_values(theta, indices):
    """Additive trait value of each sequence: sum_l theta[l, indices[:, l]].

    Parameters
    ----------
    theta : ndarray, shape (L, C)
    indices : ndarray, shape (n, L), dtype int

    Returns
    -------
    ndarray, shape (n,)
    """
    L = theta.shape[0]
    return theta[np.arange(L), indices].sum(axis=1)
