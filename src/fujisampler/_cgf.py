"""Cumulant generating function (CGF) primitives for additive trait landscapes.

The CGF is Phi(beta) = sum_l log(sum_c exp(beta * theta_lc)), where theta_lc
is the trait contribution of level c at factor l.  All tilted-sampling
methods build on these primitives.

Every function takes an optional ``logw``: an additive log-weight array of the
same shape as ``theta``, holding ``0.0`` on real levels and ``-inf`` on the
padding of factors with fewer than ``Cmax`` levels. It enters as
``p_lc ~ exp(beta * theta_lc + logw_lc)``, so padded entries get probability
zero and drop out of every sum. ``logw=None`` means every entry is a real
level, and each function then runs exactly the code it ran before factors with
unequal level counts were supported.

The exclusion must be an additive log-weight and never a ``-inf`` inside
``theta``, because a negative ``beta`` would turn that into ``+inf``.
"""

import numpy as np


# ----------------------------------------------------------------------
# Padding-aware reductions over the level axis.
# ----------------------------------------------------------------------
def allowed(theta, logw):
    """Boolean ``(L, C)`` mask of real (non-padding) levels."""
    if logw is None:
        return np.ones(theta.shape, dtype=bool)
    return np.isfinite(logw)


def row_min(theta, logw=None):
    """Smallest contribution at each factor, over real levels."""
    if logw is None:
        return theta.min(axis=1)
    return np.where(allowed(theta, logw), theta, np.inf).min(axis=1)


def row_max(theta, logw=None):
    """Largest contribution at each factor, over real levels."""
    if logw is None:
        return theta.max(axis=1)
    return np.where(allowed(theta, logw), theta, -np.inf).max(axis=1)


def row_argmin(theta, logw=None):
    """Index of the smallest contribution at each factor, over real levels."""
    if logw is None:
        return theta.argmin(axis=1)
    return np.where(allowed(theta, logw), theta, np.inf).argmin(axis=1)


def row_argmax(theta, logw=None):
    """Index of the largest contribution at each factor, over real levels."""
    if logw is None:
        return theta.argmax(axis=1)
    return np.where(allowed(theta, logw), theta, -np.inf).argmax(axis=1)


def row_mean(theta, logw=None):
    """Mean contribution at each factor, over real levels."""
    if logw is None:
        return theta.mean(axis=1)
    m = allowed(theta, logw)
    return np.where(m, theta, 0.0).sum(axis=1) / m.sum(axis=1)


def phi_bounds(theta, logw=None):
    """Achievable trait range ``(phi_min, phi_max)`` for a single trait."""
    return (float(row_min(theta, logw).sum()),
            float(row_max(theta, logw).sum()))


# ----------------------------------------------------------------------
# CGF and its derivatives.
# ----------------------------------------------------------------------
def _log_weights(theta, beta, logw):
    """``beta * theta`` plus the padding log-weights."""
    lw = beta * theta
    if logw is not None:
        lw = lw + logw
    return lw


def tilted_probs(theta, beta, logw=None):
    """Tilted probabilities p_lc(beta) = exp(beta*theta_lc + logw_lc) / Z_l.

    Parameters
    ----------
    theta : ndarray, shape (L, C)
    beta : float
    logw : ndarray, shape (L, C), optional

    Returns
    -------
    ndarray, shape (L, C)
        Rows sum to 1; padded entries are exactly 0.
    """
    lw = _log_weights(theta, beta, logw)
    lw = lw - lw.max(axis=1, keepdims=True)
    w = np.exp(lw)
    return w / w.sum(axis=1, keepdims=True)


def log_partition(theta, beta, logw=None):
    """Log partition function Phi(beta) = sum_l log(sum_c exp(beta*theta_lc))."""
    lw = _log_weights(theta, beta, logw)
    mx = lw.max(axis=1)
    return np.sum(mx + np.log(np.exp(lw - mx[:, None]).sum(axis=1)))


def psi_1(theta, beta, logw=None):
    """First derivative Phi'(beta) = expected trait under the tilted measure."""
    p = tilted_probs(theta, beta, logw)
    return np.sum(p * theta)


def psi_2(theta, beta, logw=None):
    """Second derivative Phi''(beta) = trait variance under the tilted measure."""
    p = tilted_probs(theta, beta, logw)
    mu_l = (p * theta).sum(axis=1)
    return np.sum(p * (theta - mu_l[:, None]) ** 2)


def psi_3(theta, beta, logw=None):
    """Third derivative Phi'''(beta) = third central moment under the tilted measure."""
    p = tilted_probs(theta, beta, logw)
    mu_l = (p * theta).sum(axis=1)
    return np.sum(p * (theta - mu_l[:, None]) ** 3)


def psi_4(theta, beta, logw=None):
    """Fourth derivative Phi^(4)(beta) = fourth cumulant under the tilted measure."""
    p = tilted_probs(theta, beta, logw)
    mu_l = (p * theta).sum(axis=1)
    d = theta - mu_l[:, None]
    m4 = (p * d ** 4).sum(axis=1)
    m2 = (p * d ** 2).sum(axis=1)
    return np.sum(m4 - 3.0 * m2 ** 2)


def solve_beta(theta, F, tol=1e-12, max_iter=200, logw=None):
    """Solve Phi'(beta) = F using the shared damped Newton solver."""
    # _multitrait imports the scalar density and padding helpers from this module.
    from fujisampler._multitrait import solve_beta_multi

    beta = solve_beta_multi([theta], [F], tol=tol, max_iter=max_iter, logw=logw)
    return float(beta[0])


def sigma_at(theta, phi, logw=None):
    """Saddle-point standard deviation of the tilted distribution at trait value phi.

    One-line wrapper around solve_beta + psi_2; exposes the local
    spread of the tilted distribution centered on phi, useful when
    choosing target spacing for mixture-of-tilts sampling.

    Parameters
    ----------
    theta : ndarray, shape (L, C)
    phi : float
    logw : ndarray, shape (L, C), optional

    Returns
    -------
    float
        Standard deviation sqrt(Phi''(beta*(phi))).
    """
    beta = solve_beta(theta, float(phi), logw=logw)
    return float(np.sqrt(max(psi_2(theta, beta, logw), 1e-30)))


def entropy_deficit(theta, beta, F, logw=None):
    """Entropy deficit Delta = beta*F - Phi(beta) + Phi(0).

    Equals beta*F - K(beta) where K is the normalized CGF.
    """
    return (beta * F - log_partition(theta, beta, logw)
            + log_partition(theta, 0.0, logw))


def log_density_1d(theta, phi, logw=None):
    """Log single-trait saddle-point density log rho(phi) (K=1 helper).

    The density of states rho(phi) counts how many objects have trait
    value phi. Uses the Daniels saddle-point approximation:
        log rho = Phi(beta*) - beta* * phi - 0.5 * log(2 pi Phi''(beta*))
    where beta* satisfies Phi'(beta*) = phi. Vectorized over phi.

    The public entry point is :meth:`fujisampler.Landscape.log_density`,
    which dispatches here for the single-trait case.

    Parameters
    ----------
    theta : ndarray, shape (L, C)
    phi : float or array_like
    logw : ndarray, shape (L, C), optional

    Returns
    -------
    float or ndarray
    """
    theta = np.asarray(theta, dtype=float)
    scalar = np.ndim(phi) == 0
    phi_arr = np.atleast_1d(np.asarray(phi, dtype=float))
    f_min, f_max = phi_bounds(theta, logw)

    result = np.full_like(phi_arr, -np.inf)
    for i, f in enumerate(phi_arr):
        if f <= f_min or f >= f_max:
            continue
        beta = solve_beta(theta, f, logw=logw)
        var = psi_2(theta, beta, logw)
        if var < 1e-30:
            continue
        result[i] = (log_partition(theta, beta, logw) - beta * f
                     - 0.5 * np.log(2.0 * np.pi * var))

    return float(result[0]) if scalar else result
