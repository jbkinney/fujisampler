"""Multi-trait tilted sampling: Newton solver, achievability check, boundary."""

import numpy as np

from fujisampler._cgf import (
    log_density_1d as _log_density_1d, allowed, psi_2, row_argmax,
)


def tilted_probs_multi(thetas, beta_vec, logw=None):
    """Per-factor softmax under the K-dimensional tilted distribution.

    Parameters
    ----------
    thetas : list of K arrays, each shape (L, C)
    beta_vec : ndarray, shape (K,)
    logw : ndarray, shape (L, C), optional
        Additive log-weights: 0 on real levels, -inf on padding.

    Returns
    -------
    probs : ndarray, shape (L, C)
    log_Z : ndarray, shape (L,)
        Per-factor log partition functions.
    """
    beta_vec = np.asarray(beta_vec, dtype=float)
    L, C = thetas[0].shape
    lw = np.zeros((L, C))
    for b, theta in zip(beta_vec, thetas):
        lw += b * theta
    if logw is not None:
        lw = lw + logw
    mx = lw.max(axis=1, keepdims=True)
    w = np.exp(lw - mx)
    Z = w.sum(axis=1)
    log_Z = mx.squeeze() + np.log(Z)
    probs = w / Z[:, None]
    return probs, log_Z


def expected_phi(thetas, beta_vec, logw=None):
    """Gradient of multi-trait CGF: vector of tilted means.

    Parameters
    ----------
    thetas : list of K arrays, each shape (L, C)
    beta_vec : ndarray, shape (K,)

    Returns
    -------
    phi_mean : ndarray, shape (K,)
    """
    probs, _ = tilted_probs_multi(thetas, beta_vec, logw)
    return np.array([np.sum(theta * probs) for theta in thetas])


def covariance_phi(thetas, beta_vec, logw=None):
    """Hessian of multi-trait CGF: K x K covariance matrix.

    Parameters
    ----------
    thetas : list of K arrays, each shape (L, C)
    beta_vec : ndarray, shape (K,)

    Returns
    -------
    cov : ndarray, shape (K, K)
    """
    K = len(thetas)
    if K == 1:
        # Retain the centered scalar variance to avoid subtracting large moments.
        return np.array([[psi_2(thetas[0], beta_vec[0], logw)]])
    probs, _ = tilted_probs_multi(thetas, beta_vec, logw)
    # Per-position means for each trait
    means = [(theta * probs).sum(axis=1) for theta in thetas]
    cov = np.zeros((K, K))
    for n in range(K):
        for m in range(n, K):
            cross = (thetas[n] * thetas[m] * probs).sum(axis=1)
            val = np.sum(cross - means[n] * means[m])
            cov[n, m] = cov[m, n] = val
    return cov


def log_partition_multi(thetas, beta_vec, logw=None):
    """Multi-trait log partition function Phi(beta_vec)."""
    _, log_Z = tilted_probs_multi(thetas, beta_vec, logw)
    return np.sum(log_Z)


def _log_density_multi_one(thetas, phi_vec, logw=None):
    """Log K-D saddle-point density at a single trait vector (helper)."""
    phi_vec = np.asarray(phi_vec, dtype=float)
    K = len(thetas)
    try:
        beta = solve_beta_multi(thetas, phi_vec, logw=logw)
    except ValueError:
        return -np.inf
    Phi = log_partition_multi(thetas, beta, logw)
    cov = covariance_phi(thetas, beta, logw)
    sign, logdet = np.linalg.slogdet(cov)
    if sign <= 0:
        return -np.inf
    return Phi - np.dot(beta, phi_vec) - K / 2.0 * np.log(2.0 * np.pi) - 0.5 * logdet


def log_density(*, theta=None, thetas=None, phi, logw=None):
    """Log saddle-point density of states log rho(phi).

    The density of states rho(phi) counts how many sequences have trait
    value(s) phi. Uses the Daniels saddle-point approximation; rho is -inf
    outside the achievable region.

    Exactly one of ``theta`` (single trait, K=1) or ``thetas`` (list of K
    arrays, K>=2) must be given, mirroring :class:`fujisampler.Landscape`.

    Parameters
    ----------
    theta : ndarray, shape (L, C), optional
        Single-trait contributions (K=1). Then ``phi`` is a scalar or a
        length-M array, and the return matches that shape.
    thetas : list of ndarray, optional
        K trait-contribution arrays (K>=2). Then ``phi`` is a length-K
        vector or an (M, K) array, and the return is a float or length-M
        array correspondingly.
    phi : float or array_like
        Trait value(s) at which to evaluate the density.

    Returns
    -------
    float or ndarray
    """
    if (theta is None) == (thetas is None):
        raise ValueError(
            "Provide exactly one of `theta` (K=1) or `thetas` (K>=2)."
        )

    if theta is not None:
        return _log_density_1d(np.asarray(theta, dtype=float), phi, logw)

    phi_arr = np.asarray(phi, dtype=float)
    if phi_arr.ndim == 1:                      # single (K,) vector -> float
        return _log_density_multi_one(thetas, phi_arr, logw)
    if phi_arr.ndim == 2:                      # (M, K) -> (M,)
        return np.array([_log_density_multi_one(thetas, p, logw)
                         for p in phi_arr])
    raise ValueError(
        f"With `thetas` (K={len(thetas)}), `phi` must have shape (K,) or "
        f"(M, K); got shape {phi_arr.shape}."
    )


def density(*, theta=None, thetas=None, phi, logw=None):
    """Saddle-point density of states rho(phi).

    Exponential of :func:`log_density`; see it for the calling convention.
    """
    return np.exp(log_density(theta=theta, thetas=thetas, phi=phi, logw=logw))


_ARMIJO_C = 1e-4          # sufficient-decrease constant
_MAX_BACKTRACK = 60       # halvings before the line search gives up
_DECREMENT_FLOOR = 1e-12  # Newton decrement below which f is flat to machine
_SATURATED = 1e-14        # relative move below which the tilt has saturated


def solve_beta_multi(thetas, phi_target, tol=1e-10, max_iter=100, logw=None):
    """Damped Newton for the beta whose tilted mean trait vector is phi_target.

    For one or more affinely independent traits, the log partition function
    has gradient equal to the tilted mean and positive-definite Hessian equal
    to the tilted covariance. Matching the mean to an interior target
    minimizes the coercive objective

        f(beta) = Phi(beta) - beta . phi_target,

    whose unique stationary point is the solution. Each iteration takes the
    Newton step ``Cov^-1 (phi_target - grad Phi)``, which is a descent
    direction for ``f`` because ``Cov`` is positive definite, and an Armijo
    backtracking line search **on f itself** accepts a step that decreases it.
    On each compact sublevel set the Hessian is uniformly positive definite
    and bounded, giving global convergence with Armijo backtracking.

    Outside the achievable region ``f`` has no minimizer. The tilt saturates,
    every factor collapses onto its extreme level, and the gradient stops
    moving while a residual remains. That is detected directly and raises,
    instead of being discovered by exhausting ``max_iter`` -- which, on a
    masked landscape, costs far more than solving an achievable point.

    Parameters
    ----------
    thetas : list of K arrays, each shape (L, C)
    phi_target : array_like, shape (K,)
    tol : float
        Convergence tolerance on max |residual|.
    max_iter : int

    Returns
    -------
    beta_vec : ndarray, shape (K,)

    Raises
    ------
    ValueError
        If phi_target is not in the interior of the achievable region, or
        Newton fails to converge within ``max_iter``.
    """
    phi_target = np.asarray(phi_target, dtype=float)
    K = len(thetas)
    beta = np.zeros(K)

    def objective(b):
        """f(b) = Phi(b) - b . phi_target, the convex objective."""
        return log_partition_multi(thetas, b, logw) - float(np.dot(b, phi_target))

    f_beta = objective(beta)
    phi_prev = None
    took_full_step = False
    reason = None

    for _ in range(max_iter):
        phi_current = expected_phi(thetas, beta, logw)
        residual = phi_target - phi_current
        err = np.max(np.abs(residual))
        if err < tol:
            return beta

        if not (np.isfinite(err) and np.isfinite(f_beta)):
            reason = "the objective or the residual became non-finite"
            break

        # The gradient map beta -> grad Phi(beta) is a diffeomorphism onto the
        # interior of the achievable region. If a full Newton step has left the
        # tilted mean unmoved while a residual remains, the tilt has saturated
        # on the boundary and no beta reproduces phi_target.
        if phi_prev is not None and took_full_step:
            moved = np.max(np.abs(phi_current - phi_prev))
            if moved <= _SATURATED * (1.0 + np.max(np.abs(phi_current))):
                reason = ("the tilted mean stopped moving while a residual of "
                          f"{err:.2e} remained, so phi_target is outside the "
                          "achievable region")
                break
        phi_prev = phi_current

        cov = covariance_phi(thetas, beta, logw)
        try:
            step = np.linalg.solve(cov, residual)
        except np.linalg.LinAlgError:
            reason = ("the covariance is singular, so phi_target is on or "
                      "beyond the boundary of the achievable region")
            break

        # Directional derivative of f along the Newton step is -slope.
        # Positive slope confirms a descent direction; a non-positive or
        # non-finite value means the Hessian is no longer usable.
        slope = float(np.dot(residual, step))
        if not np.isfinite(slope) or slope <= 0.0:
            reason = "the Newton step is not a descent direction"
            break

        # ``slope`` is the squared Newton decrement, and f - f* is about
        # slope/2. Once that drops below the floating-point resolution of f,
        # comparing values of f is reading rounding noise: it would reject the
        # full step and accept an arbitrarily damped one, stalling the
        # iteration short of ``tol``. This is the quadratic basin, where the
        # unit Newton step is the right one, so damping stops here and the
        # residual test at the top of the loop decides when to return.
        if slope <= _DECREMENT_FLOOR * (1.0 + abs(f_beta)):
            beta = beta + step
            f_beta = objective(beta)
            took_full_step = True
            continue

        alpha = 1.0
        f_new = None
        for _ in range(_MAX_BACKTRACK):
            cand = beta + alpha * step
            f_cand = objective(cand)
            if np.isfinite(f_cand) and f_cand <= f_beta - _ARMIJO_C * alpha * slope:
                f_new = f_cand
                break
            alpha *= 0.5
        if f_new is None:
            reason = ("the line search could not decrease the objective, so "
                      "phi_target is outside the achievable region")
            break

        beta = beta + alpha * step
        f_beta = f_new
        took_full_step = alpha == 1.0

    phi_final = expected_phi(thetas, beta, logw)
    final_err = np.max(np.abs(phi_target - phi_final))
    if final_err < tol:
        return beta

    if reason is None:
        reason = f"Newton did not converge in {max_iter} iterations"
    raise ValueError(
        f"no tilt reproduces phi_target: {reason} "
        f"(residual={final_err:.2e})."
    )


def covariance_at(thetas, phi_vec, tol=1e-10, max_iter=100, logw=None):
    """K x K saddle-point covariance at trait vector phi_vec.

    One-line wrapper around solve_beta_multi + covariance_phi;
    exposes the local covariance of the tilted distribution
    centered on phi_vec, useful when choosing target spacing for
    mixture-of-tilts sampling.

    Parameters
    ----------
    thetas : list of K ndarrays, each shape (L, C)
    phi_vec : array_like, shape (K,)
    tol, max_iter : Newton solver parameters.

    Returns
    -------
    ndarray, shape (K, K)
    """
    phi_vec = np.asarray(phi_vec, dtype=float)
    beta = solve_beta_multi(thetas, phi_vec, tol=tol, max_iter=max_iter,
                            logw=logw)
    return covariance_phi(thetas, beta, logw)


def phis_achievable(thetas, phis, tol=1e-6, max_iter=100, logw=None):
    """Check if phis is in the interior of the achievable trait region.

    The multi-trait free energy Phi(beta_vec) is strictly convex, and its
    gradient is a diffeomorphism from R^K onto the open interior of the
    achievable region. Newton convergence therefore implies phis is interior.

    Parameters
    ----------
    thetas : list of K arrays, each shape (L, C)
    phis : array_like, shape (K,)
    tol : float
    max_iter : int

    Returns
    -------
    bool
    """
    try:
        beta = solve_beta_multi(thetas, phis, tol=tol, max_iter=max_iter,
                                logw=logw)
        phi_achieved = expected_phi(thetas, beta, logw)
        return bool(np.max(np.abs(phi_achieved - np.asarray(phis))) < tol)
    except (ValueError, np.linalg.LinAlgError):
        return False


def compute_boundary_2d(theta1, theta2, factors, logw=None):
    """Exact boundary of the achievable (phi_1, phi_2) region for K=2.

    Computes boundary vertices analytically by finding all transition
    angles where the optimal level changes at any factor.

    Parameters
    ----------
    theta1, theta2 : ndarray, each shape (L, C)
    factors : FactorSet
    logw : ndarray, shape (L, C), optional

    Returns
    -------
    boundary : list of dict
        Each entry has keys 'sequence', 'levels', 'phi1', 'phi2', ordered by
        increasing rotation angle in [0, 2*pi).
    """
    theta1 = np.asarray(theta1, dtype=float)
    theta2 = np.asarray(theta2, dtype=float)
    L, C = theta1.shape
    real = allowed(theta1, logw)              # (L, C) True on real levels

    arange_L = np.arange(L)
    eps = 1e-12

    transitions = []
    for i in range(C):
        for j in range(i + 1, C):
            # Only factors where both levels exist can switch between them.
            both = real[:, i] & real[:, j]
            if not both.any():
                continue
            dx = theta1[:, i] - theta1[:, j]
            dy = theta2[:, i] - theta2[:, j]

            phi_a = np.arctan2(dy, -dx) % (2 * np.pi)
            phi_b = (phi_a + np.pi) % (2 * np.pi)

            for phi_arr in [phi_a, phi_b]:
                cos_p = np.cos(phi_arr)
                sin_p = np.sin(phi_arr)
                val_tied = theta1[:, i] * sin_p + theta2[:, i] * cos_p

                leads = both.copy()
                for k in range(C):
                    if k == i or k == j:
                        continue
                    val_k = theta1[:, k] * sin_p + theta2[:, k] * cos_p
                    # A level that does not exist at a factor never leads.
                    val_k = np.where(real[:, k], val_k, -np.inf)
                    leads &= (val_tied >= val_k - eps)

                d_prime = dx * cos_p - dy * sin_p

                for l_idx in np.where(leads)[0]:
                    angle = float(phi_arr[l_idx])
                    if d_prime[l_idx] > 0:
                        transitions.append((angle, int(l_idx), j, i))
                    else:
                        transitions.append((angle, int(l_idx), i, j))

    transitions.sort(key=lambda t: t[0])

    # At theta=0, combined = theta2, so initial optimum is argmax of theta2
    current = row_argmax(theta2, logw).copy()
    phi1 = float(theta1[arange_L, current].sum())
    phi2 = float(theta2[arange_L, current].sum())

    def record():
        levels = tuple(factors.labels[l][current[l]] for l in range(L))
        return {"sequence": factors.assemble(levels), "levels": levels,
                "phi1": phi1, "phi2": phi2}

    results = [record()]
    prev_key = (round(phi1, 10), round(phi2, 10))

    for angle, l, c_from, c_to in transitions:
        if current[l] != c_from:
            continue
        phi1 += float(theta1[l, c_to] - theta1[l, c_from])
        phi2 += float(theta2[l, c_to] - theta2[l, c_from])
        current[l] = c_to
        key = (round(phi1, 10), round(phi2, 10))
        if key != prev_key:
            results.append(record())
            prev_key = key

    return results


def sample_boundary(thetas, n_points, factors, logw=None, seed=None):
    """Sample points on the boundary of the achievable trait region.

    For each of n_points random directions d on S^{K-1}, computes the
    boundary point by picking argmax_c (d . theta_{l,c,:}) independently
    at each factor. This gives O(L*Cmax*K) cost per boundary point.

    The induced density on the boundary surface is NOT uniform -- it is
    proportional to the solid angle of each face's normal cone. For most
    practical purposes this gives good coverage.

    Parameters
    ----------
    thetas : list of K arrays, each shape (L, C)
        Per-factor trait contributions for each trait.
    n_points : int
        Number of boundary points to sample.
    factors : FactorSet
    logw : ndarray, shape (L, C), optional
    seed : int, optional
        Random seed.

    Returns
    -------
    sequences : list of str
        Boundary objects (may contain duplicates when different
        directions map to the same face/vertex).
    phis : ndarray, shape (n_points, K)
        Trait values at each boundary point.
    """
    K = len(thetas)
    L, C = thetas[0].shape

    rng = np.random.default_rng(seed)

    # Sample directions uniformly on S^{K-1}
    z = rng.standard_normal((n_points, K))
    directions = z / np.linalg.norm(z, axis=1, keepdims=True)

    # Stack thetas into (K, L, C)
    theta_stack = np.stack(thetas)

    # Combined scores: (n_points, L, C)
    combined = np.einsum('nk,klc->nlc', directions, theta_stack)

    # Best level at each factor for each direction: (n_points, L). Padding
    # is driven to -inf so it is never the argmax; -inf is safe here because
    # this is an argmax over a linear score, not an exponential.
    if logw is not None:
        combined = np.where(allowed(thetas[0], logw)[None, :, :],
                            combined, -np.inf)
    indices = combined.argmax(axis=2)

    sequences = factors.strings(indices)

    # Compute trait values: for each trait k, phi_k = sum_l theta_k[l, c_l]
    phis = np.zeros((n_points, K))
    for k in range(K):
        phis[:, k] = np.array(
            [thetas[k][l, indices[:, l]] for l in range(L)]
        ).sum(axis=0)

    return sequences, phis
