"""Public :class:`Landscape` object for an additive trait landscape.

A ``Landscape`` fixes the additive model at construction. The model is ``L``
independent **factors**, each with its own set of **levels**; exactly one
level is chosen per factor, and each level carries a ``K``-vector of additive
trait contributions. When every factor has the same set of single-character
levels this is an ordinary sequence landscape, and the dense ``theta`` /
``thetas`` arguments describe it directly.

A ``Landscape`` scores objects and answers questions about the saddle-point
density of states rho(phi) and the achievable region:

* ``evaluate`` -- the trait value(s) phi of one or more objects;
* ``assemble`` -- the string form of a choice of levels;
* ``density`` / ``log_density`` -- the density of states rho(phi);
* ``beta`` / ``sigma`` / ``covariance`` -- local tilt and spread;
* ``contains`` -- is phi inside the achievable region?
* ``boundary`` -- the boundary of the achievable region;
* ``optimal_target`` -- the entropy-maximizing target for a region;
* ``place_targets`` -- place target points for region-spanning sampling;
* ``mean_constrained_sampler`` / ``region_constrained_sampler`` /
  ``region_spanning_sampler`` -- build a sampler (one per sampling method in
  the paper) on this landscape.

Every sampler composes a ``Landscape`` internally (``sampler.landscape``),
but a ``Landscape`` is fully usable on its own.
"""

import numpy as np

from fujisampler._cgf import (
    solve_beta, sigma_at, psi_2, phi_bounds, row_mean, row_argmin, row_argmax,
)
from fujisampler._factors import from_theta, from_factors
from fujisampler._multitrait import (
    log_density as _log_density_fn,
    density as _density_fn,
    phis_achievable,
    compute_boundary_2d,
    sample_boundary,
    solve_beta_multi,
    covariance_phi,
)
from fujisampler._targets import (
    _place_targets_grid,
    _place_targets_1d,
    _place_targets_bridson,
    _place_targets_anisotropic,
)


class Landscape:
    """An additive trait landscape: scores objects and its density of states.

    Exactly one of ``theta`` (single trait, K=1), ``thetas`` (a list of K
    arrays, K>=2) or ``factors`` must be given.

    With ``theta`` / ``thetas`` every factor shares one single-character
    alphabet, and ``alphabet`` is required. ``NaN`` marks a level with no
    measured effect, which is **excluded from the model**; a finite value,
    including ``0.0``, is an effect of that size. Excluding a level changes
    the achievable range and the entropy, so write ``0.0`` when a level is
    present but has no effect. The ``NaN`` pattern must be identical across
    the arrays of ``thetas``.

    With ``factors`` each factor carries its own levels and they need not be
    single characters, which covers restricted per-position alphabets and the
    assembly of scored parts.

    Parameters
    ----------
    theta : array_like, shape (L, C), optional
        Per-factor contributions for a single trait (K=1).
    thetas : list of array_like, optional
        K per-factor contribution arrays, each (L, C) (K = len(thetas)).
    factors : sequence of dict, or dict of str to dict, optional
        Each factor maps a level label to its trait contribution: a scalar
        for K=1 or a length-K sequence for K>=2. A dict of mappings also
        names the factors, in order.
    alphabet : str or list of str, optional
        Required with ``theta`` / ``thetas``, and not accepted with
        ``factors``. A standard name (``'dna'``, ``'rna'``, ``'protein'``,
        ``'protein*'``) or a list of ``C`` single-character labels.
    template : str, optional
        A ``str.format`` template assembling the chosen levels into one
        string, e.g. ``'{up}TTT{m35}'`` for named factors or ``'{0}GC{1}'``
        for unnamed ones. Literal text is fixed scaffolding outside the
        model. ``None`` (default) concatenates the chosen levels in factor
        order, which for single-character levels is the plain sequence.
    n_traits : int, optional
        K, with ``factors``. Inferred from the contribution shape when not
        given.
    tol, max_iter : float, int
        Newton solver parameters.

    Attributes
    ----------
    K : int
        Number of traits.
    L : int
        Number of factors.
    factors : FactorSet
        The factors, their level labels, their names and the template.
    alphabet : list of str or None
        The shared single-character alphabet, or ``None`` when the factors
        do not share one.
    phi_min, phi_max : float
        Achievable trait range (K=1 only).
    """

    def __init__(self, *, theta=None, thetas=None, factors=None,
                 alphabet=None, template=None, n_traits=None,
                 tol=1e-10, max_iter=100):
        given = [n for n, v in (("theta", theta), ("thetas", thetas),
                                ("factors", factors)) if v is not None]
        if len(given) != 1:
            raise ValueError(
                "Provide exactly one of `theta` (K=1), `thetas` (K>=2) or "
                f"`factors`; got {given if given else 'none'}."
            )

        if factors is not None:
            if alphabet is not None:
                raise ValueError(
                    "`alphabet` applies to `theta`/`thetas` only; with "
                    "`factors` the level labels come from the mappings."
                )
            padded, fset = from_factors(factors, template=template,
                                        n_traits=n_traits)
        else:
            if n_traits is not None:
                raise ValueError(
                    "`n_traits` applies to `factors` only; with `theta` K is "
                    "1 and with `thetas` K is len(thetas)."
                )
            dense = [theta] if theta is not None else list(thetas)
            padded, fset = from_theta(dense, alphabet, template=template)

        self.factors = fset
        self.K = len(padded)
        self.L = fset.L
        self.alphabet = fset.alphabet
        self._logw = fset.logw

        if self.K == 1:
            self._theta = padded[0]
            self.phi_min, self.phi_max = phi_bounds(self._theta, self._logw)
        else:
            self._thetas = padded

        self._tol = tol
        self._max_iter = max_iter

    # ------------------------------------------------------------------
    @property
    def levels(self):
        """Level labels of each factor: a list of ``L`` lists of str."""
        return [list(x) for x in self.factors.labels]

    @property
    def names(self):
        """Factor names, or ``None`` when the factors are unnamed."""
        return None if self.factors.names is None else list(self.factors.names)

    def __repr__(self):
        return (f"Landscape(K={self.K}, L={self.L}, "
                f"n_levels={self.factors.n_levels.tolist()!r})")

    def assemble(self, levels):
        """Assemble one choice of levels into its string form.

        ``levels`` is a sequence of ``L`` level labels, one per factor, as
        found in :attr:`Library.levels`.
        """
        return self.factors.assemble(levels)

    # ------------------------------------------------------------------
    def _kw(self):
        kw = ({"theta": self._theta} if self.K == 1
              else {"thetas": self._thetas})
        kw["logw"] = self._logw
        return kw

    # ------------------------------------------------------------------
    # Sampler factories. One per sampling method in the paper; thin
    # wrappers that construct the corresponding class with
    # ``landscape=self``. Direct construction (e.g.
    # ``RegionConstrainedSampler(landscape=ls, ...)``) works identically.
    # ------------------------------------------------------------------
    def mean_constrained_sampler(self, *, target):
        """Build a :class:`MeanConstrainedSampler` on this landscape."""
        from fujisampler.samplers import MeanConstrainedSampler
        return MeanConstrainedSampler(landscape=self, target=target)

    def region_constrained_sampler(self, *, region, target=None):
        """Build a :class:`RegionConstrainedSampler` on an interval or polygon."""
        from fujisampler.samplers import RegionConstrainedSampler
        return RegionConstrainedSampler(landscape=self, region=region, target=target)

    def region_spanning_sampler(self, *, region=None, targets=None,
                                method="grid", acceptance_prob=None,
                                deconvolve=True, **placement_kw):
        """Build a :class:`RegionSpanningSampler` on this landscape.

        The mixture always targets a uniform trait density (via the internal
        deconvolution). Pass ``acceptance_prob`` -- a callable on an array of
        trait values returning per-sequence acceptance probabilities in
        ``[0, 1]`` -- to obtain any other trait distribution by rejection.
        Values are used as-is (no renormalization); any value outside
        ``[0, 1]`` raises a ``ValueError``.
        """
        from fujisampler.samplers import RegionSpanningSampler
        return RegionSpanningSampler(landscape=self, region=region,
                                     targets=targets, method=method,
                                     acceptance_prob=acceptance_prob,
                                     deconvolve=deconvolve, **placement_kw)

    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    def evaluate(self, *, seq=None, seqs=None, levels=None):
        """Additive trait value(s) phi of one or more objects.

        Exactly one of ``seq`` (one assembled string), ``seqs`` (an iterable
        of them) or ``levels`` must be given.

        ``levels`` is always unambiguous: pass one tuple of ``L`` level
        labels, or an iterable of such tuples, as found in
        :attr:`Library.levels`. ``seq`` / ``seqs`` split an assembled string
        back into levels, which is determined only when the levels of each
        factor all have the same length; otherwise this raises and asks for
        ``levels``.

        Returns
        -------
        For one object: a float (K=1) or a length-K ndarray (K>=2).
        For several: an ndarray of shape ``(N,)`` (K=1) or ``(N, K)``
        (K>=2).
        """
        given = [n for n, v in (("seq", seq), ("seqs", seqs),
                                ("levels", levels)) if v is not None]
        if len(given) != 1:
            raise ValueError(
                "Provide exactly one of `seq`, `seqs` or `levels`; got "
                f"{given if given else 'none'}."
            )
        thetas = [self._theta] if self.K == 1 else self._thetas

        if levels is not None:
            items = list(levels)
            # One choice is a sequence of level labels (strings); several
            # choices are a sequence of those.
            one = bool(items) and isinstance(items[0], str)
            items = [items] if one else [list(x) for x in items]
            rows = np.empty((len(items), self.L), dtype=int)
            for i, choice in enumerate(items):
                if len(choice) != self.L:
                    raise ValueError(
                        f"got {len(choice)} levels for {self.L} factors."
                    )
                for l, lab in enumerate(choice):
                    try:
                        rows[i, l] = self.factors.labels[l].index(lab)
                    except ValueError:
                        who = (repr(self.factors.names[l])
                               if self.factors.names else str(l))
                        raise ValueError(
                            f"{lab!r} is not a level of factor {who}; its "
                            f"levels are {self.factors.labels[l]!r}."
                        ) from None
        else:
            one = seq is not None
            items = [seq] if one else list(seqs)
            rows = np.empty((len(items), self.L), dtype=int)
            for i, obj in enumerate(items):
                rows[i] = self.factors.parse(obj)

        cols = np.arange(self.L)
        phi = np.stack([t[cols, rows].sum(axis=1) for t in thetas], axis=1)
        if self.K == 1:
            phi = phi[:, 0]                       # (N,)
        return float(phi[0]) if (one and self.K == 1) else \
            (phi[0] if one else phi)

    # ------------------------------------------------------------------
    def density(self, phi):
        """Saddle-point density of states rho(phi)."""
        return _density_fn(phi=phi, **self._kw())

    def log_density(self, phi):
        """Log saddle-point density of states log rho(phi)."""
        return _log_density_fn(phi=phi, **self._kw())

    def beta(self, phi):
        """Tilt beta at trait value phi (scalar K=1, vector K>=2)."""
        if self.K == 1:
            return solve_beta(self._theta, float(phi), tol=self._tol,
                              max_iter=self._max_iter, logw=self._logw)
        return solve_beta_multi(self._thetas, np.asarray(phi, dtype=float),
                                tol=self._tol, max_iter=self._max_iter,
                                logw=self._logw)

    def sigma(self, phi):
        """Saddle-point standard deviation at phi (K=1 only)."""
        if self.K != 1:
            raise ValueError(
                "sigma is only defined for single-trait densities (K=1); "
                f"this density has K={self.K}. Use covariance for K>=2."
            )
        return sigma_at(self._theta, float(phi), self._logw)

    def covariance(self, phi):
        """Local saddle-point covariance at phi.

        Returns a scalar variance for K=1 or a (K, K) matrix for K>=2.
        """
        if self.K == 1:
            beta = solve_beta(self._theta, float(phi), tol=self._tol,
                              max_iter=self._max_iter, logw=self._logw)
            return float(max(psi_2(self._theta, beta, self._logw), 1e-30))
        beta = solve_beta_multi(self._thetas, np.asarray(phi, dtype=float),
                                tol=self._tol, max_iter=self._max_iter,
                                logw=self._logw)
        return covariance_phi(self._thetas, beta, self._logw)

    def mean(self):
        """Mean trait value(s) of the untilted (beta=0) distribution.

        The beta=0 distribution is uniform over objects, so its mean is the
        average of the trait contributions over each factor's levels, summed
        over factors. Returns a float (K=1) or a length-K ndarray (K>=2).
        """
        if self.K == 1:
            return float(row_mean(self._theta, self._logw).sum())
        return np.array([row_mean(t, self._logw).sum()
                         for t in self._thetas])

    def optimal_target(self, region):
        """Maximize tilted sequence entropy over the convex hull of a region.

        Parameters
        ----------
        region : array_like
            Closed interval (lo, hi) for one trait, or ordered vertices of
            a simple polygon of shape (N, 2) for two traits.

        Returns
        -------
        float or ndarray
            Optimal mean for the proposal. For a concave polygon this may
            lie outside the polygon. Sampling still uses the original region.
        """
        from fujisampler._region import _Region
        return _Region(self.K, region).optimal_target(self)

    def contains(self, phi):
        """Whether phi lies in the interior of the achievable region."""
        if self.K == 1:
            f = float(phi)
            return bool(self.phi_min < f < self.phi_max)
        return phis_achievable(self._thetas, np.asarray(phi, dtype=float),
                               tol=self._tol, max_iter=self._max_iter,
                               logw=self._logw)

    def boundary(self, n_points=1000, return_seqs=False, seed=None):
        """Boundary of the achievable trait region.

        Returns an array of boundary points in trait space:

        * K=1: the two endpoints, shape ``(2,)`` = ``[phi_min, phi_max]``.
        * K=2: the exact polygon vertices, shape ``(N, 2)``.
        * K>=3: ``n_points`` sampled boundary points, shape ``(N, K)``.

        Parameters
        ----------
        n_points : int
            Number of boundary points to sample (K>=3 only).
        return_seqs : bool
            If True, also return the length-N list of sequences realizing
            the boundary points. For K=1 these are the min/max sequences.
        seed : int, optional
            Random seed (K>=3 sampling only).

        Returns
        -------
        phis : ndarray
            Boundary points (see shapes above).
        seqs : list of str
            Only if ``return_seqs`` is True.
        """
        if self.K == 1:
            phis = np.array([self.phi_min, self.phi_max])
            if not return_seqs:
                return phis
            ends = np.stack([row_argmin(self._theta, self._logw),
                             row_argmax(self._theta, self._logw)])
            return phis, self.factors.strings(ends)

        if self.K == 2:
            verts = compute_boundary_2d(self._thetas[0], self._thetas[1],
                                        self.factors, self._logw)
            phis = np.array([[v["phi1"], v["phi2"]] for v in verts])
            if not return_seqs:
                return phis
            return phis, [v["sequence"] for v in verts]

        seqs, phis = sample_boundary(self._thetas, n_points, self.factors,
                                     logw=self._logw, seed=seed)
        if not return_seqs:
            return phis
        return phis, seqs

    # ------------------------------------------------------------------
    # Target placement (for region-spanning sampling).
    # ------------------------------------------------------------------
    _PLACEMENT_METHODS = ("grid", "adaptive_grid_1d", "bridson",
                          "adaptive_bridson")

    def place_targets(self, *, method, spacing=None, phi_init=None,
                      phi_low=None, phi_high=None, relative_spacing=1.0,
                      resolution=0.0, constraint=None,
                      max_num_gridpoints=100_000,
                      n_candidates=30, time_budget_s=None, seed=None):
        """Place target points for region-spanning sampling.

        A single dispatcher over four placement strategies, selected by
        ``method``:

        * ``'grid'`` (any K) -- a regular tensor-product grid, filtered
          for achievability and ``constraint``. Honors ``phi_low`` /
          ``phi_high``. Each axis is partitioned independently by the
          one-dimensional uniform-grid rule: a target at the midpoint of
          ``[lo, hi]``, then outward in both directions by the absolute
          step ``spacing``, stopping before either bound
          (``phi_j = (lo + hi) / 2 + j * Delta`` for every integer ``j``
          with ``|j * Delta| < (hi - lo) / 2``). Each axis grid is
          therefore symmetric about the box midpoint, always contains it,
          and always has an odd number of points -- just the midpoint when
          ``spacing`` is at least half the box width. Endpoints are
          excluded, so up to ``spacing`` of slack is left at each end; the
          grid does not tile the box. ``spacing`` is required.

          The default box is the bounding box of the accessible region, so
          it spans each trait's full dynamic range and the default lattice
          -- the product of the per-axis counts -- can be very large, with
          every point costing an achievability solve. Pass ``phi_low`` /
          ``phi_high`` to restrict it. ``max_num_gridpoints`` caps the
          lattice size and is checked before any point is enumerated.
        * ``'adaptive_grid_1d'`` (K=1 only) -- an adaptive walk outward
          from the interval midpoint with step ``relative_spacing *
          sigma(phi)``, so spacing tracks the local saddle-point spread.
          Honors ``phi_low`` / ``phi_high``.
        * ``'bridson'`` (any K) -- Bridson's Poisson-disk algorithm with a
          minimum Euclidean ``spacing``, grown outward from ``phi_init``.
        * ``'adaptive_bridson'`` (K>=2 only) -- anisotropic Bridson, where
          the exclusion ball is a per-target Mahalanobis ellipsoid scaled
          by the local saddle-point covariance. ``relative_spacing`` is
          the dimensionless Mahalanobis threshold rho (rho=1 is the
          1-sigma ellipsoid); ``resolution`` regularizes the covariance
          to keep the ellipsoid from collapsing near the boundary.

        Parameters
        ----------
        method : str
            One of ``'grid'``, ``'adaptive_grid_1d'``, ``'bridson'``,
            ``'adaptive_bridson'``.
        spacing : float
            For ``'grid'``: the absolute step between adjacent targets
            along every axis, in trait-space units (required). For
            ``'bridson'``: the required minimum Euclidean distance between
            points.
        phi_init : float or array_like, shape (K,)
            Required by ``'bridson'`` and ``'adaptive_bridson'``; the seed
            point. Must be achievable and satisfy ``constraint``.
        phi_low, phi_high : float or array_like, optional
            Box bounds for ``'grid'`` (per-axis) and interval bounds for
            ``'adaptive_grid_1d'``. Default to the achievable extremes.
        relative_spacing : float
            Spacing as a multiple of the local saddle-point spread, used
            by ``'adaptive_grid_1d'`` (sigma multiple) and
            ``'adaptive_bridson'`` (Mahalanobis threshold rho).
        resolution : float
            Covariance regularizer (trait-space units) for
            ``'adaptive_bridson'``.
        constraint : callable, optional
            Predicate on a trait value (scalar for K=1, vector for K>=2);
            only targets with ``constraint(phi)`` True are kept.
        max_num_gridpoints : int
            For ``'grid'`` only (ignored by the other methods, as
            ``spacing`` is by ``'adaptive_bridson'``): cap on the size of
            the projected tensor-product lattice, checked before any point
            is enumerated or any achievability solve is run. This is a
            foot-gun stop, not a performance promise -- a lattice near the
            cap is still slow to filter.
        n_candidates : int
            Candidates tested per active point (``'bridson'`` /
            ``'adaptive_bridson'``).
        time_budget_s : float, optional
            Wall-clock cap in seconds for ``'bridson'`` and
            ``'adaptive_bridson'``. ``None`` (the default) runs to
            completion.
        seed : int, optional
            Random seed (stochastic methods).

        Returns
        -------
        targets : ndarray
            Shape ``(M,)`` for K=1 and ``(M, K)`` for K>=2. For the
            Bridson methods ``targets[0]`` is ``phi_init``.
        """
        if method not in self._PLACEMENT_METHODS:
            raise ValueError(
                f"unknown method {method!r}; valid methods are "
                f"{', '.join(self._PLACEMENT_METHODS)}."
            )

        thetas = [self._theta] if self.K == 1 else self._thetas

        # K=1 constraints take a scalar; the multi-trait helpers pass a
        # (K,) vector. Adapt so a user's scalar constraint still works.
        if constraint is None:
            accept = lambda phi: True
        elif self.K == 1:
            accept = lambda phi: bool(constraint(float(np.atleast_1d(phi)[0])))
        else:
            accept = lambda phi: bool(constraint(phi))

        if method == "adaptive_grid_1d":
            if self.K != 1:
                raise ValueError(
                    "method='adaptive_grid_1d' is only defined for "
                    f"single-trait landscapes (K=1); this landscape has "
                    f"K={self.K}. Use method='grid' or 'adaptive_bridson'."
                )
            targets = _place_targets_1d(
                self._theta, phi_low=phi_low, phi_high=phi_high,
                logw=self._logw, relative_spacing=relative_spacing,
            )
            if constraint is not None:
                targets = targets[[bool(constraint(float(p)))
                                   for p in targets]]
            return targets

        if method == "grid":
            if spacing is None:
                raise ValueError("method='grid' requires `spacing`.")
            lo = None if phi_low is None else \
                np.atleast_1d(np.asarray(phi_low, dtype=float))
            hi = None if phi_high is None else \
                np.atleast_1d(np.asarray(phi_high, dtype=float))
            targets = _place_targets_grid(
                thetas, accept, spacing, logw=self._logw,
                phi_low=lo, phi_high=hi,
                max_num_gridpoints=max_num_gridpoints,
                tol=self._tol, max_iter=self._max_iter,
            )
            if self.K == 1:
                return targets[:, 0]
            return targets

        # Bridson / adaptive_bridson share phi_init handling.
        if method == "adaptive_bridson" and self.K == 1:
            raise ValueError(
                "method='adaptive_bridson' is only defined for multi-trait "
                f"landscapes (K>=2); this landscape has K={self.K}. "
                "Use method='adaptive_grid_1d'."
            )
        if phi_init is None:
            raise ValueError(f"method={method!r} requires `phi_init`.")
        phi_init = np.atleast_1d(np.asarray(phi_init, dtype=float))
        if phi_init.shape != (self.K,):
            raise ValueError(
                f"phi_init must have shape ({self.K},); got {phi_init.shape}."
            )

        if method == "bridson":
            if spacing is None:
                raise ValueError("method='bridson' requires `spacing`.")
            targets = _place_targets_bridson(
                thetas, accept, spacing, phi_init, logw=self._logw,
                n_candidates=n_candidates, tol=self._tol,
                max_iter=self._max_iter, time_budget_s=time_budget_s,
                seed=seed,
            )
        else:  # adaptive_bridson, K>=2
            targets = _place_targets_anisotropic(
                thetas, accept, phi_init, logw=self._logw,
                relative_spacing=relative_spacing, resolution=resolution,
                n_candidates=n_candidates, time_budget_s=time_budget_s,
                tol=self._tol, max_iter=self._max_iter, seed=seed,
            )

        if self.K == 1:
            return targets[:, 0]          # (M, 1) -> (M,)
        return targets
