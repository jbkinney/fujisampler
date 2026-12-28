"""Target-point placement strategies for region-spanning sampling.

These are internal helpers behind the public placement method
:meth:`fujisampler.Landscape.place_targets`, which dispatches on a
``method`` argument; placement is kept separate from weight optimization
and sampling. The strategies are:

- ``_place_targets_grid`` (``method='grid'``): a regular tensor-product
  grid in K-D over the achievable box, each axis anchored at the box
  midpoint and stepped outward by an absolute spacing, filtered for
  achievability and a user-supplied constraint.
- ``_place_targets_1d`` (``method='adaptive_grid_1d'``): an adaptive walk
  in 1-D where consecutive targets are spaced by ``relative_spacing``
  times the local saddle-point sigma.
- ``_place_targets_bridson`` (``method='bridson'``): Bridson Poisson-disk
  placement in K-D using an isotropic Euclidean exclusion radius,
  restricted to achievable points satisfying a user-supplied constraint.
- ``_place_targets_anisotropic`` (``method='adaptive_bridson'``):
  anisotropic dart throwing in K-D using a per-target Mahalanobis
  exclusion ellipsoid scaled by the local saddle-point covariance
  (asymmetric form of Li, Wei, Sander, Fu 2010).
"""

import itertools
import time

import numpy as np

from fujisampler._cgf import sigma_at, row_min, row_max
from fujisampler._multitrait import (
    phis_achievable,
    solve_beta_multi,
    covariance_phi,
)


_GRID_RTOL = 1e-9


def _deadline(time_budget_s):
    """Return a ``() -> bool`` that is True once the budget is exhausted."""
    if time_budget_s is None:
        return lambda: False
    t0 = time.perf_counter()
    return lambda: time.perf_counter() - t0 >= time_budget_s


def _grid_half_count(lo, hi, delta):
    """Steps taken in each direction by the midpoint-anchored uniform walk.

    Closed form for the walk of ``_place_targets_1d`` with a constant step:
    the largest ``n`` with ``mid + n*delta < hi`` (equivalently
    ``mid - n*delta > lo``), i.e. the largest integer strictly below
    ``(hi - lo) / (2*delta)``.

    Two properties make the closed form necessary rather than merely tidy.
    It is O(1), so the lattice size can be checked before a single point is
    materialized -- an accumulating walk would have to run to completion
    first, which is exactly what ``max_num_gridpoints`` exists to prevent.
    And it is drift-free: when ``delta`` divides the half-width evenly the
    outermost candidates land exactly on the bounds, and an accumulating
    ``phi += delta`` decides their inclusion by rounding error, admitting
    one direction while rejecting the other and yielding an asymmetric
    even-length axis. A ratio within ``_GRID_RTOL`` of an integer is
    snapped to it, so a step that lands on an endpoint up to round-off
    counts as reaching it and is excluded on both sides.
    """
    half_width = 0.5 * (hi - lo)
    if half_width <= 0:
        return 0
    ratio = half_width / delta
    if not np.isfinite(ratio):
        raise ValueError(
            f"spacing={delta!r} is too small for the box [{lo}, {hi}]"
        )
    nearest = round(ratio)
    if abs(ratio - nearest) <= _GRID_RTOL * max(1.0, abs(ratio)):
        ratio = float(nearest)
    return max(int(np.ceil(ratio)) - 1, 0)


def _place_targets_grid(thetas, constraint, spacing, *, logw=None,
                        phi_low=None, phi_high=None,
                        max_num_gridpoints=100_000,
                        tol=1e-10, max_iter=100):
    """Place K-D target points on a regular tensor-product grid.

    Each axis is partitioned independently by the one-dimensional
    uniform-grid rule: anchor a target at the midpoint of ``[lo, hi]``,
    then step outward in both directions by the absolute spacing
    ``Delta``, stopping in each direction once the next point would reach
    the bound. Equivalently, the targets on axis ``k`` are

    .. math::
        \\phi_j = \\tfrac{1}{2}(lo + hi) + j \\Delta,
        \\quad j \\in \\mathbb{Z}, \\quad
        |j \\Delta| < \\tfrac{1}{2}(hi - lo),

    and targets are placed at every point of the Cartesian product of the
    per-axis grids. Because the anchor is the midpoint and the bound test
    is symmetric in ``j``, each axis grid is symmetric about the box
    midpoint, always contains it, and always has an odd number of points
    (just the midpoint alone when ``Delta > (hi - lo) / 2``). Endpoints are
    excluded, so up to ``Delta`` of slack is left at each end -- the grid
    does not tile the box.

    Grid points are then kept only if they lie in the interior of the
    achievable trait region and satisfy ``constraint``. For K=1 the box
    equals the exact achievable range ``[phi_min, phi_max]``; for K>=2 the
    per-axis box (each axis spanning that trait's own min/max attainable
    value) is the bounding box of the achievable region and so a superset
    of it, hence the achievability filter.

    Because that default box spans each trait's full dynamic range, the
    default lattice is the product of the per-axis counts and can be very
    large -- and every point costs a saddle-point achievability solve.
    Pass ``phi_low`` / ``phi_high`` to restrict the box to the region of
    interest. ``max_num_gridpoints`` caps the lattice size and is checked
    before any point is enumerated.

    Parameters
    ----------
    thetas : list of K ndarrays, each shape (L, C)
        Per-position trait contributions for each of K traits.
    constraint : callable
        Function mapping a trait vector (shape ``(K,)``) to bool. Only
        grid points for which ``constraint(phi)`` is True are kept.
    spacing : float
        The absolute grid step ``Delta`` along every axis, in trait-space
        units. Required.
    phi_low, phi_high : array_like, shape (K,), optional
        Per-axis box bounds. Each defaults to the per-trait achievable
        extreme (min for ``phi_low``, max for ``phi_high``), i.e. the
        bounding box of the achievable region.
    max_num_gridpoints : int
        Maximum number of points in the full tensor-product lattice,
        before the achievability and constraint filters. Raises
        ``ValueError`` if the projected lattice exceeds it.
    tol, max_iter : float / int
        Forwarded to ``phis_achievable``.

    Returns
    -------
    targets : ndarray, shape (M, K)
        Grid points passing both filters.
    """
    K = len(thetas)
    spacing = float(spacing)
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("spacing must be a positive finite number")
    max_num_gridpoints = int(max_num_gridpoints)
    if max_num_gridpoints < 1:
        raise ValueError("max_num_gridpoints must be a positive integer")

    lo_default = np.array([row_min(t, logw).sum() for t in thetas])
    hi_default = np.array([row_max(t, logw).sum() for t in thetas])
    lo = lo_default if phi_low is None else np.asarray(phi_low, dtype=float)
    hi = hi_default if phi_high is None else np.asarray(phi_high, dtype=float)
    if lo.shape != (K,) or hi.shape != (K,):
        raise ValueError(f"phi_low/phi_high must have shape ({K},)")
    bad = np.flatnonzero(hi <= lo)
    if bad.size:
        raise ValueError(
            f"phi_high must exceed phi_low on every axis; got "
            f"phi_low >= phi_high on axis/axes {bad.tolist()}"
        )

    mid = 0.5 * (lo + hi)
    n_half = [_grid_half_count(lo[k], hi[k], spacing) for k in range(K)]
    counts = [2 * n + 1 for n in n_half]

    # The per-axis counts are closed-form, so the lattice size is known
    # exactly before a single point is materialized -- let alone before any
    # saddle-point achievability solve. Check it here, while the check is
    # still free.
    total = 1
    for c in counts:
        total *= c
    if total > max_num_gridpoints:
        breakdown = " x ".join(str(c) for c in counts)
        raise ValueError(
            f"method='grid' would place {total:,} target points on the "
            f"tensor-product lattice ({breakdown} points per axis), "
            f"exceeding max_num_gridpoints={max_num_gridpoints:,}. Increase "
            f"`spacing`, restrict the box with `phi_low`/`phi_high`, or "
            f"raise `max_num_gridpoints`."
        )

    thin = [k for k in range(K) if n_half[k] == 0]
    if thin:
        import warnings
        warnings.warn(
            f"spacing={spacing} is at least half the box width on axis/axes "
            f"{thin}, which therefore contribute only the box midpoint "
            f"({[float(mid[k]) for k in thin]}); decrease `spacing` or widen "
            f"the box with `phi_low`/`phi_high`.", stacklevel=2)

    axes = [mid[k] + spacing * np.arange(-n_half[k], n_half[k] + 1)
            for k in range(K)]

    targets = []
    for combo in itertools.product(*axes):
        phi = np.array(combo, dtype=float)
        if not constraint(phi):
            continue
        if not phis_achievable(thetas, phi, tol=tol, max_iter=max_iter,
                               logw=logw):
            continue
        targets.append(phi)

    if not targets:
        import warnings
        warnings.warn(
            f"all {total:,} grid points were rejected by the constraint "
            f"and/or the achievability filter; returning an empty target "
            f"array. Decrease `spacing`, or check `constraint` / `phi_low` / "
            f"`phi_high`.", stacklevel=2)
        return np.empty((0, K))

    return np.array(targets)


def _place_targets_1d(theta, phi_low=None, phi_high=None, logw=None,
                     relative_spacing=1.0):
    """Place 1-D target points by an adaptive walk outward from the midpoint.

    Starting at the midpoint of ``[phi_low, phi_high]``, the walk steps
    outward in both directions with explicit step
    ``phi_next = phi + relative_spacing * sigma(phi)``, where ``sigma``
    is the local saddle-point standard deviation. The walk stops at the
    interval boundaries.

    Parameters
    ----------
    theta : ndarray, shape (L, C)
        Per-position trait contributions.
    phi_low, phi_high : float, optional
        Interval bounds. Default to ``(phi_min, phi_max)`` derived from
        ``theta``.
    relative_spacing : float
        Spacing between neighboring targets, as a multiple of the local
        saddle-point sigma.

    Returns
    -------
    targets : ndarray, shape (M,)
        Target trait values, in increasing order.
    """
    theta = np.asarray(theta, dtype=float)
    f_min = row_min(theta, logw).sum()
    f_max = row_max(theta, logw).sum()
    phi_low = f_min if phi_low is None else float(phi_low)
    phi_high = f_max if phi_high is None else float(phi_high)
    rs = float(relative_spacing)
    phi0 = 0.5 * (phi_low + phi_high)

    right = []
    phi = phi0
    while True:
        phi_next = phi + rs * sigma_at(theta, phi, logw)
        if phi_next >= phi_high:
            break
        right.append(phi_next)
        phi = phi_next

    left = []
    phi = phi0
    while True:
        phi_next = phi - rs * sigma_at(theta, phi, logw)
        if phi_next <= phi_low:
            break
        left.append(phi_next)
        phi = phi_next

    return np.array(list(reversed(left)) + [phi0] + right)


def _place_targets_bridson(thetas, constraint, spacing, phi_init, *,
                           logw=None, n_candidates=30, tol=1e-10,
                           max_iter=100, time_budget_s=None, seed=None):
    """Place K-D target points by Bridson's Poisson-disk algorithm.

    Targets are constrained to the interior of the achievable trait
    region and to satisfy ``constraint(phi)``.

    Parameters
    ----------
    thetas : list of K ndarrays, each shape (L, C)
        Per-position trait contributions for each of K traits.
    constraint : callable
        Function mapping a trait vector (shape ``(K,)``) to bool. Only
        candidate points for which ``constraint(phi)`` is True are kept.
    spacing : float
        Minimum Euclidean distance between target points (in
        trait-space units).
    phi_init : array_like, shape (K,)
        Seed point. Must be in the interior of the achievable region and
        must satisfy ``constraint(phi_init)``.
    n_candidates : int
        Number of candidate points tested per active point.
    tol, max_iter : floats / ints
        Forwarded to ``phis_achievable`` for the achievability check.
    time_budget_s : float, optional
        Wall-clock cap in seconds. The loop returns as soon as this
        budget is exhausted. ``None`` (the default) runs to completion.
    seed : int, optional
        Random seed for the placement.

    Returns
    -------
    targets : ndarray, shape (M, K)
        Placed target points, with ``targets[0] == phi_init``.
    """
    K = len(thetas)
    phi_init = np.asarray(phi_init, dtype=float)
    if phi_init.shape != (K,):
        raise ValueError(
            f"phi_init must have shape ({K},), got {phi_init.shape}"
        )
    if not phis_achievable(thetas, phi_init, tol=tol, max_iter=max_iter,
                           logw=logw):
        raise ValueError(
            "phi_init is not in the interior of the achievable region"
        )
    if not constraint(phi_init):
        raise ValueError("phi_init does not satisfy the constraint")

    rng = np.random.default_rng(seed)
    spacing = float(spacing)
    cell_size = spacing / np.sqrt(K)
    search_radius = int(np.ceil(np.sqrt(K)))
    offsets = np.array(list(
        np.ndindex(*([2 * search_radius + 1] * K))
    )) - search_radius

    def _grid_key(point):
        return tuple(np.floor(point / cell_size).astype(int))

    def _too_close(candidate, grid, points):
        ckey = _grid_key(candidate)
        for off in offsets:
            nkey = tuple(ckey[d] + off[d] for d in range(K))
            if nkey in grid:
                if np.linalg.norm(candidate - points[grid[nkey]]) < spacing:
                    return True
        return False

    grid = {_grid_key(phi_init): 0}
    points = [phi_init.copy()]
    active = [0]

    expired = _deadline(time_budget_s)

    while active:
        if expired():
            break
        idx = rng.integers(len(active))
        center = points[active[idx]]

        found = False
        for _ in range(n_candidates):
            if expired():
                break
            direction = rng.standard_normal(K)
            direction /= np.linalg.norm(direction)
            radius = (rng.uniform(spacing ** K, (2 * spacing) ** K)) ** (1.0 / K)
            candidate = center + radius * direction

            if _too_close(candidate, grid, points):
                continue
            if not constraint(candidate):
                continue
            if not phis_achievable(thetas, candidate, logw=logw,
                                   tol=tol, max_iter=max_iter):
                continue

            new_idx = len(points)
            points.append(candidate)
            active.append(new_idx)
            grid[_grid_key(candidate)] = new_idx
            found = True
            break

        if not found:
            active[idx] = active[-1]
            active.pop()

    return np.array(points)


def _place_targets_anisotropic(thetas, constraint, phi_init, *, logw=None,
                               relative_spacing=1.0, resolution=0.0,
                               n_candidates=30, time_budget_s=None,
                               tol=1e-10, max_iter=100, seed=None):
    """Place K-D target points by anisotropic Bridson Poisson-disk sampling.

    Variant of Bridson's algorithm in which the Euclidean exclusion ball
    is replaced by a per-target Mahalanobis ellipsoid scaled by the
    local saddle-point covariance :math:`\\Sigma_m = \\Phi''(\\vec\\beta_m)`.
    Candidates are drawn from a Mahalanobis-warped annulus around each
    active point: for active point :math:`m` with Cholesky factor
    :math:`L_m` of :math:`\\Sigma_m`, a candidate is
    :math:`\\vec y = \\vec\\phi^{*}_m + L_m (t \\vec u)` for unit
    direction :math:`\\vec u` on :math:`S^{K-1}` and Mahalanobis radius
    :math:`t \\in [\\rho, 2\\rho]`. Equivalent to standard isotropic
    Bridson run in whitened coordinates around each active point and
    warped back to trait space.

    The conflict check uses the asymmetric form of Li, Wei, Sander, Fu
    (2010)'s "max conflict metric": a candidate :math:`\\vec y` is
    rejected if
    :math:`(\\vec y - \\vec\\phi^{*}_m)^\\top \\Sigma_m^{-1}
    (\\vec y - \\vec\\phi^{*}_m) < \\rho^2` for any placed target
    :math:`m`, where :math:`\\rho` is ``relative_spacing``.

    Parameters
    ----------
    thetas : list of K ndarrays, each shape (L, C)
        Per-position trait contributions for each of K traits.
    constraint : callable
        Function mapping a trait vector (shape ``(K,)``) to bool.
    phi_init : array_like, shape (K,)
        Seed point. Must be in the interior of the achievable region
        and must satisfy ``constraint(phi_init)``.
    relative_spacing : float
        Mahalanobis distance threshold ``rho`` (dimensionless).
        ``rho=1`` corresponds to the 1-sigma ellipsoid of the local
        tilted Gaussian.
    resolution : float
        Covariance regularizer (in trait-space units). The covariance
        used both for the candidate annulus and for the conflict check
        is ``Sigma_m + resolution**2 * I``. This floors the smallest
        eigenvalue at ``resolution**2``, preventing the exclusion
        ellipsoid from collapsing in directions where the local
        saddle-point sigma is vanishing (typically near the boundary
        of the achievable region). Default 0 disables the regularizer.
    n_candidates : int
        Number of candidate points tested per active point before it
        is removed from the active list (analogous to Bridson 2007's
        ``k``).
    time_budget_s : float, optional
        Wall-clock cap in seconds. The loop returns as soon as this
        budget is exhausted. ``None`` (the default) runs to completion.
    tol, max_iter : float / int
        Forwarded to ``solve_beta_multi`` and ``phis_achievable``.
    seed : int, optional
        Random seed.

    Returns
    -------
    targets : ndarray, shape (M, K)
        Placed target points with ``targets[0] == phi_init``.
    """
    K = len(thetas)
    phi_init = np.asarray(phi_init, dtype=float)
    if phi_init.shape != (K,):
        raise ValueError(
            f"phi_init must have shape ({K},), got {phi_init.shape}"
        )
    if not phis_achievable(thetas, phi_init, tol=tol, max_iter=max_iter,
                           logw=logw):
        raise ValueError(
            "phi_init is not in the interior of the achievable region"
        )
    if not constraint(phi_init):
        raise ValueError("phi_init does not satisfy the constraint")

    rho = float(relative_spacing)
    rho2 = rho * rho
    res2 = float(resolution) ** 2

    rng = np.random.default_rng(seed)

    def _chol_and_inv(phi):
        """Return Cholesky factor L and inverse of regularized Sigma at phi.

        The covariance returned is Sigma + resolution**2 * I so that the
        candidate annulus and the conflict check use the same regularized
        ellipsoid.
        """
        beta = solve_beta_multi(thetas, phi, tol=tol, max_iter=max_iter,
                                logw=logw)
        cov = covariance_phi(thetas, beta, logw)
        if res2 > 0:
            cov = cov + res2 * np.eye(K)
        sign, _ = np.linalg.slogdet(cov)
        if sign <= 0:
            cov = cov + 1e-12 * np.eye(K)
        L = np.linalg.cholesky(cov)
        inv = np.linalg.inv(cov)
        return L, inv

    L0, inv0 = _chol_and_inv(phi_init)
    points = [phi_init.copy()]
    L_list = [L0]
    inv_list = [inv0]
    active = [0]

    expired = _deadline(time_budget_s)

    while active:
        if expired():
            break
        idx = rng.integers(len(active))
        m = active[idx]
        L_m = L_list[m]

        found = False
        for _ in range(n_candidates):
            if expired():
                break

            # Mahalanobis annulus: unit direction on S^{K-1}, Mahalanobis
            # radius t in [rho, 2*rho] uniform-by-volume. Then warp to
            # trait space via the Cholesky factor: candidate = phi_m + L_m (t u).
            u = rng.standard_normal(K)
            u /= np.linalg.norm(u)
            t = rng.uniform(rho ** K, (2 * rho) ** K) ** (1.0 / K)
            candidate = points[m] + L_m @ (t * u)

            if not constraint(candidate):
                continue
            if not phis_achievable(thetas, candidate, logw=logw,
                                   tol=tol, max_iter=max_iter):
                continue

            # Asymmetric Mahalanobis conflict check against all placed
            # points using each placed point's own inverse covariance.
            conflict = False
            for i, p in enumerate(points):
                diff = candidate - p
                if float(diff @ inv_list[i] @ diff) < rho2:
                    conflict = True
                    break
            if conflict:
                continue

            try:
                L_new, inv_new = _chol_and_inv(candidate)
            except (ValueError, np.linalg.LinAlgError):
                continue

            points.append(candidate)
            L_list.append(L_new)
            inv_list.append(inv_new)
            active.append(len(points) - 1)
            found = True
            break

        if not found:
            active[idx] = active[-1]
            active.pop()

    return np.array(points)
