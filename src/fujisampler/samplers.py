"""Sampler classes for tilted sampling from additive trait landscapes.

This module exposes one public class for each sampling method in the paper.
Each class fully specifies a target distribution at construction, and
``sample`` only draws from it:

* :class:`MeanConstrainedSampler` -- mean-constrained sampling: one tilted
  distribution whose mean trait value is ``target``.
* :class:`RegionConstrainedSampler` -- region-constrained sampling:
  uniform sampling of sequences in a closed interval or polygon.
* :class:`RegionSpanningSampler` -- region-spanning sampling: a uniform
  trait density over a ``region`` or explicit ``targets`` (deconvolved
  mixture of tilts), optionally reshaped into any other density via
  ``acceptance_prob``.

All three take a required ``landscape=`` keyword; ``K``, ``alphabet``,
``tol`` and ``max_iter`` come from it. There is no ``theta``/``thetas``
source axis and no separate ``constraint`` keyword: ``region`` is the
region specification for the two region samplers, and data (``target``/``targets``)
is kept distinct from the placement ``method``.
"""

import numpy as np

from fujisampler._cgf import psi_1
from fujisampler._mixture import _TiltedMixture
from fujisampler._region import _Region


# ==========================================================================
# Public sampler classes: one per sampling method in the paper.
#
# Each class's constructor signature is the definition of its method, so
# the user never decodes keyword combinations. All three take a required
# ``landscape=`` keyword (K/alphabet/tol/max_iter come from it), compose a
# single ``_TiltedMixture`` engine, and share ``sample(n, ...) -> Library``.
#
#   MeanConstrainedSampler    -- one tilt whose mean trait value is target.
#   RegionConstrainedSampler  -- max-entropy over sequences in a region R
#                                (trait density follows rho|_R).
#   RegionSpanningSampler     -- a chosen trait density (uniform default)
#                                over a region or explicit targets.
# ==========================================================================


class _BaseSampler:
    """Shared machinery for the three public sampler classes.

    Holds the ``landscape``, the ``_TiltedMixture`` engine, and a common
    ``sample``. Subclasses build the engine and set the (optional) hard
    ``_accept`` and probabilistic ``_accept_prob`` callbacks in ``__init__``.
    Not part of the public API.
    """

    def __init__(self, landscape):
        if landscape is None:
            raise ValueError("landscape= is required.")
        self.landscape = landscape
        self.K = landscape.K
        self.L = landscape.L
        self.factors = landscape.factors
        self.alphabet = landscape.alphabet
        self._accept = None
        self._accept_prob = None
        self._engine = None

    def _build_engine(self, targets, *, target_density=None, deconvolve=True):
        """Construct the single ``_TiltedMixture`` over ``targets``."""
        ls = self.landscape
        engine_thetas = ls._theta if self.K == 1 else ls._thetas
        self._engine = _TiltedMixture(
            engine_thetas, targets, target_density=target_density,
            factors=self.factors, logw=ls._logw, deconvolve=deconvolve,
            tol=ls._tol, max_iter=ls._max_iter,
        )
        self.betas = self._engine.betas
        self.covs = self._engine.covs
        self.weights = self._engine.weights
        self.last_efficiency = float("nan")
        self.last_proposed = self.last_accepted = 0

    def sample(self, n, *, seed=None, min_efficiency=None, batch_size=None,
               time_budget_s=None, tqdm=False):
        """Draw ``n`` sequences from the configured distribution.

        Parameters
        ----------
        n : int
            Number of sequences to return.
        seed : int, optional
            Random seed.
        min_efficiency : float, optional
            Acceptance-rate floor. After each batch the running efficiency
            (accepted / proposed) is compared against ``min_efficiency``; if
            it falls below, sampling stops, a warning is issued, and the
            short library is returned. ``None`` (default) imposes no floor,
            so sampling loops until ``n`` are accepted (unless
            ``time_budget_s`` trips first). The accepted/proposed fraction of
            the last call is available as ``.last_efficiency``. The counts
            ``.last_accepted`` and ``.last_proposed`` include the full final
            batch before subsampling the library to size ``n``.
        batch_size : int, optional
            Proposals drawn per rejection round, fixed for the whole call.
            ``None`` (default) uses ``max(n, 1000)``.
        time_budget_s : float, optional
            Wall-clock cap in seconds, checked after each batch. ``None``
            (default) imposes no limit. On timeout with fewer than ``n``
            accepted, a warning is issued and the short library returned.
        tqdm : bool
            If True, show a text progress bar tracking accepted toward ``n``.

        Returns
        -------
        Library
            Has ``.sequences`` (list of str), ``.phi`` (ndarray of shape
            ``(n,)`` for ``K=1`` or ``(n, K)`` otherwise), ``.levels`` (the
            level chosen at each factor) and ``.indices``.
        """
        lib = self._engine.sample(
            n, seed=seed, accept_batch=self._accept, accept_prob=self._accept_prob,
            min_efficiency=min_efficiency, batch_size=batch_size,
            time_budget_s=time_budget_s, tqdm=tqdm,
        )
        self.last_efficiency = self._engine.last_efficiency
        self.last_proposed = self._engine.last_proposed
        self.last_accepted = self._engine.last_accepted
        return lib


class MeanConstrainedSampler(_BaseSampler):
    """Mean-constrained sampling: maximum entropy given a mean trait value.

    Draws from the single tilted distribution whose mean trait value is
    ``target``. Every draw is kept.

    Parameters
    ----------
    landscape : Landscape
        The additive trait landscape (required).
    target : float or array_like
        The mean trait value: a scalar for ``K=1`` or a length-``K`` vector
        for ``K>=2``.

    Attributes
    ----------
    target : float or ndarray
        The target: a float (``K=1``) or an ndarray of shape ``(K,)``.
    beta : float or ndarray
        The tilt at the target: a float (``K=1``) or an ndarray of shape
        ``(K,)``.
    """

    def __init__(self, *, landscape, target):
        super().__init__(landscape)
        t = np.asarray(target, dtype=float)
        if self.K == 1:
            if t.ndim != 0:
                raise ValueError(
                    f"For K=1, target must be a scalar; got shape {t.shape}.")
            targets = t.reshape(1)
        else:
            if t.shape != (self.K,):
                raise ValueError(
                    f"For K={self.K}, target must have shape ({self.K},); "
                    f"got {t.shape}.")
            targets = t.reshape(1, self.K)

        self._build_engine(targets)
        if self.K == 1:
            self.target = float(targets[0])
            self.beta = float(self.betas[0])
        else:
            self.target = targets[0].copy()
            self.beta = np.asarray(self.betas[0], dtype=float)


class _RegionSampler(_BaseSampler):
    def __init__(self, landscape, region):
        super().__init__(landscape)
        if self.K not in (1, 2):
            raise ValueError("Region sampling supports only K=1 and K=2.")
        self._geometry = None if region is None else _Region(self.K, region)
        self.region = None if region is None else self._geometry.region
        if self.region is not None:
            self._accept = self.contains

    def contains(self, phi):
        """Test one trait vector or a batch, including region boundaries.

        With explicit targets and no region, all trait vectors are admitted.
        """
        if self._geometry is not None:
            return self._geometry.contains(phi)
        shape = np.shape(phi)
        if self.K == 2:
            if shape[-1:] != (2,):
                raise ValueError("Expected a trait vector of length 2 or an (N, 2) array.")
            shape = shape[:-1]
        return np.ones(shape, dtype=bool) if shape else True


class RegionConstrainedSampler(_RegionSampler):
    """Sample uniformly from all sequences in a closed region.

    Parameters
    ----------
    landscape : Landscape
        An additive landscape with one or two traits.
    region : array_like
        A closed interval (lo, hi) for one trait. For two traits, supply
        ordered vertices of a simple polygon of shape (N, 2). Either
        orientation is allowed. Repeating the first vertex is optional.
    target : float or array_like, optional
        Interior point of the accessible region used to tilt the proposal.
        Defaults to Landscape.optimal_target(region). A manual target can
        reduce efficiency but preserves uniformity.

    Attributes
    ----------
    region : tuple or ndarray
        A copy of the supplied interval or polygon.
    target, beta : float or ndarray
        The proposal mean and its aligned tilt.
    delta : float
        Maximum of beta dot (target - vertex) over hull vertices.
        Subtracting delta from the log acceptance probability ensures
        the probability is at most one throughout the region.
    """

    def __init__(self, *, landscape, region, target=None):
        super().__init__(landscape, region)
        if region is None:
            raise ValueError("Provide an interval or polygon as region.")
        if target is None:
            t = np.asarray(self._geometry.optimal_target(landscape))
        else:
            t = np.array(target, dtype=float, copy=True)
            if t.shape != (() if self.K == 1 else (2,)) or not np.isfinite(t).all():
                raise ValueError("Expected a finite scalar (K=1) or a length-2 target (K=2).")
            self._geometry.validate_target(landscape, t)
        self._build_engine(t[None])
        t.setflags(write=False)
        self.target = float(t) if self.K == 1 else t
        self.beta = self.betas[0]
        if self.K == 1:
            mean = psi_1(landscape._theta, self.beta, landscape._logw)
            if not abs(mean - self.target) <= landscape._tol:
                raise ValueError("The tilt did not converge at the requested target.")
        self.delta = float(np.max(self._exponent(self._geometry.vertices)))
        if not np.isfinite(self.delta):
            raise ValueError("Could not establish a finite acceptance bound.")
        self._accept_prob = self._probability

    def _exponent(self, phi):
        diff = self.target - phi
        return diff * self.beta if self.K == 1 else diff @ self.beta

    def _probability(self, phi):
        return np.exp(self._exponent(phi) - self.delta)


class RegionSpanningSampler(_RegionSampler):
    """Region-spanning sampling: a uniform trait density over a region,
    optionally reshaped into any other density by rejection.

    Draws from a *mixture* of tilted distributions whose weights are set by
    deconvolution so the realized trait density is approximately uniform over
    the region (this corrects for unevenly-spaced targets). Unlike
    region-constrained sampling, the result is in general *not* maximum
    entropy over sequences: it over-represents the trait values that few
    sequences realize. It is maximum entropy given its realized trait
    distribution.

    To obtain a non-uniform trait distribution, pass ``acceptance_prob``: the
    uniform draws are then kept with the given per-sequence probability. Because
    this is rejection on top of an (approximately) flat base, any target shape
    that is bounded above by that base is reproduced exactly -- including
    features far sharper than the tilted-component width, which the mixture
    weights alone cannot resolve.

    Targets are either supplied explicitly (``targets=``) or placed over a
    ``region`` by ``method`` (forwarded to
    :meth:`Landscape.place_targets`).

    Parameters
    ----------
    landscape : Landscape
        The additive trait landscape (required).
    region : tuple or list, optional
        Restricts both the placement and the accepted draws. Same form as
        for :class:`RegionConstrainedSampler`: ``K=1``: a ``(lo, hi)``
        interval. ``K=2``: ordered vertices of a simple polygon with
        shape (N, 2). Required unless ``targets`` is given.
    targets : array_like, optional
        Explicit target points: shape ``(M,)`` (``K=1``) or ``(M, K)``.
        When given, ``method`` and the placement parameters are ignored.
    method : str
        Placement strategy when ``targets`` is ``None``: ``'grid'``
        (default), ``'adaptive_grid_1d'`` (``K=1``), ``'bridson'``, or
        ``'adaptive_bridson'`` (``K=2``). Forwarded to
        :meth:`Landscape.place_targets`.
    acceptance_prob : callable, optional
        Reshapes the trait distribution by rejection. Called on an array of
        trait values -- shape ``(n,)`` for ``K=1`` or ``(n, K)`` for
        ``K=2`` -- and must return a length-``n`` array of acceptance
        probabilities in ``[0, 1]``. Each uniform draw is kept with its
        probability. ``None`` (default) keeps the uniform distribution.
        The caller owns the absolute scale: the returned values are used
        as-is (no renormalization), and any value outside ``[0, 1]`` raises
        a ``ValueError``. To realize a target density ``q(phi)`` efficiently,
        pass ``q`` scaled by a fixed constant so its peak over the region is
        1 (a larger peak just lowers the overall acceptance rate).
    deconvolve : bool
        If True (default), choose the mixture weights by deconvolution so the
        trait density is approximately uniform. If False, weight every target
        equally; the trait density is then not uniform in general.
    **placement_kw
        Extra keyword arguments forwarded to
        :meth:`Landscape.place_targets` (e.g. ``spacing``,
        ``relative_spacing``, ``resolution``, ``phi_init``, ``seed``,
        ``time_budget_s``, ``n_candidates``, ``max_num_gridpoints``).
        Note that for ``method='grid'`` with ``K=2`` the placement box is
        *not* derived from ``region`` -- only the K=1 interval form sets
        ``phi_low`` / ``phi_high``, so a K=2 region acts purely as a
        filter over the full achievable bounding box. Pass ``phi_low`` /
        ``phi_high`` here to restrict the lattice to the region of
        interest.

    Attributes
    ----------
    targets : ndarray
        The target points used to build the mixture.
    region : tuple, ndarray or None
        A copy of the supplied interval or polygon, if given.
    """

    def __init__(self, *, landscape, region=None, targets=None,
                 method="grid", acceptance_prob=None, deconvolve=True,
                 **placement_kw):
        super().__init__(landscape, region)
        if region is None and targets is None:
            raise ValueError(
                "Provide `region` (to place targets) or explicit `targets`.")

        if targets is not None:
            targets_arr = self._validate_targets(targets)
        else:
            targets_arr = self._place(region, method, placement_kw)

        self.targets = targets_arr
        # Deconvolve toward a uniform target density (target_density=None),
        # or use equal weights when deconvolve=False.
        self._build_engine(targets_arr, deconvolve=deconvolve)
        # Optional reshaping: keep each uniform draw with probability
        # acceptance_prob(phi). The engine calls its accept_prob per draw with
        # a scalar phi (K=1) or a length-K vector (K=2); the user callable is
        # array-valued, so wrap a single draw as a length-1 batch and unwrap.
        if acceptance_prob is not None:
            self._accept_prob = self._make_accept_prob(acceptance_prob)

    def _make_accept_prob(self, user_fn):
        """Adapt an array-valued acceptance_prob to the engine's per-draw call.

        The user is responsible for returning values in ``[0, 1]``; a value
        outside that range is an error (raised here, not silently clipped).
        """
        def check(a):
            a = float(a)
            if not (0.0 <= a <= 1.0):
                raise ValueError(
                    f"acceptance_prob returned {a}, outside [0, 1]; it must "
                    "return acceptance probabilities in [0, 1].")
            return a
        if self.K == 1:
            def accept_prob(phi):
                return check(np.asarray(user_fn(np.atleast_1d(float(phi))))[0])
        else:
            def accept_prob(phi):
                row = np.asarray(phi, dtype=float).reshape(1, self.K)
                return check(np.asarray(user_fn(row))[0])
        return accept_prob

    # ------------------------------------------------------------------
    def _validate_targets(self, targets):
        t = np.asarray(targets, dtype=float)
        if self.K == 1:
            if t.ndim != 1:
                raise ValueError(
                    f"For K=1, targets must be 1-D (M,); got {t.shape}.")
            return t
        if t.ndim != 2 or t.shape[1] != self.K:
            raise ValueError(
                f"For K={self.K}, targets must have shape (M, {self.K}); "
                f"got {t.shape}.")
        return t

    def _place(self, region, method, placement_kw):
        """Place targets over ``region`` via Landscape.place_targets."""
        ls = self.landscape
        kw = dict(placement_kw)
        # K=1 interval region -> phi_low/phi_high for grid/adaptive methods.
        if "constraint" in kw:
            raise TypeError("Specify the sampling region with region=.")
        kw["constraint"] = self.contains
        if self.K == 1:
            lo, hi = float(region[0]), float(region[1])
            kw.setdefault("phi_low", lo)
            kw.setdefault("phi_high", hi)
        # Auto-seed bridson methods inside the region if no phi_init given.
        if method in ("bridson", "adaptive_bridson") and "phi_init" not in kw:
            kw["phi_init"] = self._geometry.placement_seed(ls)
        return ls.place_targets(method=method, **kw)
