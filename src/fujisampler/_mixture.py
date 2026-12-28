"""Mixture-of-tilts sampling.

Given a set of M target points :math:`\\{\\vec{\\phi}^*_m\\}` in trait
space, this module:

1. Solves :math:`\\nabla\\Phi(\\vec{\\beta}_m) = \\vec{\\phi}^*_m` for each
   target.
2. Computes the per-target covariance
   :math:`\\Sigma_m = \\Phi''(\\vec{\\beta}_m)`.
3. Builds a dispersion matrix
   :math:`D_{nm} = p_{\\vec{\\beta}_m}(\\vec{\\phi}^*_n)` from
   saddle-point Gaussian densities.
4. Solves :math:`D\\vec{w} \\approx \\vec{t}` for nonnegative weights
   via NNLS, where :math:`\\vec{t}` encodes the target trait
   density at the target points.
5. Samples by drawing component :math:`m` with probability :math:`w_m`,
   then drawing a sequence from the tilted distribution at
   :math:`\\vec{\\beta}_m`.

The construction is dimension-agnostic: ``targets`` may be 1-D
(shape ``(M,)``) for a single trait or 2-D (shape ``(M, K)``) for
:math:`K \\geq 2` traits.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import nnls

from fujisampler._cgf import solve_beta, psi_2, tilted_probs
from fujisampler._draw import draw_indices, trait_values
from fujisampler._factors import FactorSet, resolve_alphabet
from fujisampler._multitrait import (
    solve_beta_multi,
    covariance_phi,
    tilted_probs_multi,
)


@dataclass
class Library:
    """A library of sampled objects and their trait values.

    Attributes
    ----------
    sequences : list of str
        The sampled objects, each assembled into one string: the chosen
        level of every factor, in factor order, with the landscape's
        template literals in between. For an ordinary fixed-alphabet
        landscape this is the sampled sequence.
    phi : ndarray
        Trait values; shape (n,) for single-trait, (n, K) for multi-trait.
    levels : list of tuple of str
        The level chosen at each factor, one tuple of length ``L`` per
        sampled object. Unlike ``sequences`` this is always unambiguous,
        and it is the form :meth:`fujisampler.Landscape.evaluate` accepts
        as ``levels=``.
    indices : ndarray, shape (n, L), dtype int
        The same choices as integer level indices.
    """
    sequences: list
    phi: np.ndarray
    levels: list = None
    indices: np.ndarray = None


class _TiltedMixture:
    """Weighted mixture of tilted distributions over a set of target points.

    Internal engine shared by the public sampler classes in
    :mod:`fujisampler.samplers`; not part of the public API.

    The mixture is constructed so that, evaluated at the targets, its
    density approximates a user-specified target density.

    Parameters
    ----------
    thetas : ndarray or list of ndarrays
        Trait contributions. A single ``(L, C)`` array for ``K=1`` or a
        list of ``K`` such arrays for ``K >= 2``.
    targets : ndarray
        Target trait points: shape ``(M,)`` for ``K=1`` or ``(M, K)``
        for ``K >= 2``.
    target_density : callable, optional
        Function ``q(phi) -> float`` (1-D) or ``q(phi_vec) -> float``
        (multi-D) returning the desired trait density at each target.
        If ``None``, a uniform density (``t_n = 1/M``) is used.
    constraint : callable, optional
        Function mapping a trait value (scalar for ``K=1``, vector for
        multi-trait) to bool. When set, ``sample`` rejects objects
        for which ``constraint(phi)`` is False. Pass an explicit
        ``accept=`` to ``sample`` to override this for a given draw.
    factors : FactorSet, optional
        The landscape's factors and levels, used to render draws. Exactly
        one of ``factors`` or ``alphabet`` must be given.
    alphabet : str or list of str, optional
        Shorthand for a uniform single-character alphabet shared by every
        factor; builds the ``FactorSet`` itself.
    logw : ndarray, shape (L, C), optional
        Additive log-weights marking padded levels; see
        :mod:`fujisampler._factors`. Taken from ``factors`` when not given.
    deconvolve : bool
        If True (default), solve the NNLS problem ``D w ~= t`` so the mixture
        density matches the target density at the targets. If False, use the
        target density ``t`` directly as the mixture weights (a uniform
        ``t = 1/M`` then gives equal-weight components).
    tol, max_iter : floats / ints
        Convergence parameters forwarded to the multi-trait Newton solver.

    Attributes
    ----------
    K : int
        Number of traits (1 for the scalar case).
    targets : ndarray
        Target points, with the same shape as the input.
    betas : ndarray
        Tilts, shape ``(M,)`` or ``(M, K)``.
    covs : ndarray
        Per-target covariances; shape ``(M,)`` for ``K=1`` (variances)
        or ``(M, K, K)``.
    D : ndarray
        Dispersion matrix, shape ``(M, M)``.
    weights : ndarray
        Mixture weights, shape ``(M,)``, summing to 1.
    constraint : callable or None
        The ``constraint`` argument as supplied; used as the default
        rejection callback in ``sample``.
    """

    def __init__(self, thetas, targets, *, target_density=None,
                 constraint=None, factors=None, alphabet=None, logw=None,
                 deconvolve=True, tol=1e-10, max_iter=100):
        # Detect K and normalize inputs.
        if isinstance(thetas, np.ndarray) and thetas.ndim == 2:
            self._multi = False
            self.thetas = np.asarray(thetas, dtype=float)
            L, C = self.thetas.shape
            self.K = 1
            targets = np.asarray(targets, dtype=float)
            if targets.ndim != 1:
                raise ValueError(
                    "For a single trait theta (2-D array), targets must be "
                    f"1-D; got shape {targets.shape}"
                )
            self.targets = targets
        else:
            self._multi = True
            self.thetas = [np.asarray(t, dtype=float) for t in thetas]
            self.K = len(self.thetas)
            L, C = self.thetas[0].shape
            targets = np.asarray(targets, dtype=float)
            if targets.ndim != 2 or targets.shape[1] != self.K:
                raise ValueError(
                    f"targets must have shape (M, {self.K}); got {targets.shape}"
                )
            self.targets = targets

        if factors is None:
            factors = FactorSet([resolve_alphabet(alphabet, C)] * L)
        elif alphabet is not None:
            raise ValueError("give `factors` or `alphabet`, not both")
        self.factors = factors
        self.alphabet = factors.alphabet
        self.logw = factors.logw if logw is None else logw
        self._L = L
        self._C = C
        self.constraint = constraint
        self.deconvolve = deconvolve

        M = len(self.targets)
        if M == 0:
            raise ValueError("targets must contain at least one point")

        # Step 1-2: solve per-target tilts and covariances.
        if not self._multi:
            self.betas = np.array([
                solve_beta(self.thetas, float(phi), tol=tol,
                           max_iter=max_iter, logw=self.logw)
                for phi in self.targets
            ])
            self.covs = np.array([
                max(psi_2(self.thetas, b, self.logw), 1e-30)
                for b in self.betas
            ])
        else:
            self.betas = np.array([
                solve_beta_multi(self.thetas, phi, tol=tol,
                                 max_iter=max_iter, logw=self.logw)
                for phi in self.targets
            ])
            self.covs = np.array([
                covariance_phi(self.thetas, b, self.logw) for b in self.betas
            ])

        # Per-component cached per-position probabilities, used for sampling.
        if not self._multi:
            self._probs = np.stack([
                tilted_probs(self.thetas, b, self.logw) for b in self.betas
            ])  # shape (M, L, C)
        else:
            self._probs = np.stack([
                tilted_probs_multi(self.thetas, b, self.logw)[0]
                for b in self.betas
            ])  # shape (M, L, C)

        # Step 3: dispersion matrix D[n, m] = N(phi*_n; phi*_m, cov_m).
        self.D = self._build_dispersion_matrix()

        # Step 4: target vector t. `target_density` may be None (uniform), a
        # callable evaluated at each target, or a precomputed length-M array
        # of relative weights.
        if target_density is None:
            t = np.full(M, 1.0 / M)
        else:
            if callable(target_density):
                if not self._multi:
                    t = np.array([float(target_density(float(phi)))
                                  for phi in self.targets])
                else:
                    t = np.array([float(target_density(np.asarray(phi)))
                                  for phi in self.targets])
            else:
                t = np.asarray(target_density, dtype=float)
                if t.shape != (M,):
                    raise ValueError(
                        f"target_density array must have shape ({M},); "
                        f"got {t.shape}"
                    )
            if np.any(t < 0):
                raise ValueError("target_density returned a negative value")
            s = t.sum()
            if s == 0:
                raise ValueError(
                    "target_density evaluated to zero at every target"
                )
            t = t / s
        self.target = t

        # Step 5: mixture weights, then L1-normalize. With deconvolution, solve
        # the NNLS problem D w ~= t so the mixture density matches the target
        # density at the targets. Without it, use the target density directly
        # as the weights (so a uniform t = 1/M gives equal-weight components).
        if self.deconvolve:
            w, _ = nnls(self.D, t)
        else:
            w = t.copy()
        if w.sum() < 1e-30:
            w = np.ones(M)
        self.weights = w / w.sum()
        # Accepted/proposed fraction of the most recent sample() call.
        self.last_efficiency = float("nan")

    # ------------------------------------------------------------------
    def _build_dispersion_matrix(self):
        M = len(self.targets)
        D = np.zeros((M, M))
        if not self._multi:
            sigmas = np.sqrt(self.covs)
            for m in range(M):
                z = (self.targets - self.targets[m]) / sigmas[m]
                D[:, m] = np.exp(-0.5 * z * z) / (sigmas[m] * np.sqrt(2.0 * np.pi))
        else:
            log2pi = np.log(2.0 * np.pi)
            for m in range(M):
                cov = self.covs[m]
                sign, logdet = np.linalg.slogdet(cov)
                if sign <= 0:
                    cov = cov + 1e-12 * np.eye(self.K)
                    sign, logdet = np.linalg.slogdet(cov)
                inv = np.linalg.inv(cov)
                diff = self.targets - self.targets[m]                   # (M, K)
                quad = np.einsum('ni,ij,nj->n', diff, inv, diff)
                log_norm = -0.5 * (self.K * log2pi + logdet)
                D[:, m] = np.exp(log_norm - 0.5 * quad)
        return D

    # ------------------------------------------------------------------
    def sample(self, n, *, seed=None, accept=None, accept_prob=None,
               accept_batch=None, min_efficiency=None,
               batch_size=None, time_budget_s=None, tqdm=False):
        """Draw ``n`` sequences from the mixture.

        Parameters
        ----------
        n : int
            Number of accepted sequences to return.
        seed : int, optional
            Random seed.
        accept : callable, optional
            Function mapping a trait value (scalar for ``K=1``, vector
            for multi-trait) to bool. Sequences for which ``accept(phi)``
            is False are rejected. If ``None``, defaults to the
            ``constraint`` supplied at construction (no filtering if
            neither was provided).
        accept_prob : callable, optional
            Function mapping a trait value to an acceptance *probability*
            in ``[0, 1]``, applied as a second, stochastic filter *after*
            the hard ``accept`` test: a draw is kept with probability
            accept_prob(phi). Values outside [0, 1] are errors.
        accept_batch : callable, optional
            Vectorized membership test applied before per-draw acceptance.
        min_efficiency : float, optional
            Acceptance-rate floor. After each batch the running efficiency
            (accepted / proposed) is compared against ``min_efficiency``; if
            it falls below, sampling stops, a warning is issued, and the
            (short) library is returned. This is the "give up on an
            infeasible target" condition. ``None`` (default) imposes no
            floor, so sampling loops until ``n`` are accepted (unless
            ``time_budget_s`` trips first). Set a value in ``(0, 1]``
            (e.g. ``1e-2``) to abort when fewer than that fraction of draws
            are accepted.
        batch_size : int, optional
            Number of proposals drawn per rejection round (fixed for the
            whole call). ``None`` (default) uses ``max(n, 1000)`` -- large
            enough that an unfiltered request fills in one round, floored so
            the efficiency estimate is stable for small ``n``.
        time_budget_s : float, optional
            Wall-clock cap (seconds), checked after each batch. ``None``
            (default) imposes no time limit.
        tqdm : bool
            If True, show a text progress bar tracking accepted toward ``n``.

        Returns
        -------
        result : object with ``sequences`` (list[str]) and ``phi``
            (ndarray of shape ``(n,)`` or ``(n, K)``) attributes.

        Notes
        -----
        If any stop condition (``min_efficiency`` or ``time_budget_s``)
        trips before ``n`` are accepted, a warning is issued and the
        (possibly short) library is returned. ``self.last_efficiency`` is set
        to the accepted/proposed fraction of this call (NaN if nothing was
        proposed).
        """
        import time

        self.last_efficiency = float("nan")
        if n <= 0:
            return self._library(np.empty((0, self._L), dtype=np.intp),
                                 np.empty(0, dtype=np.intp))

        if accept is None:
            accept = self.constraint

        rng = np.random.default_rng(seed)
        # Accepted draws are kept as integer level indices; the strings are
        # assembled once at the end, so rejection does no string work.
        accepted_idx = []
        accepted_phis = []
        n_batch = max(int(batch_size) if batch_size is not None
                      else max(n, 1000), 1)
        n_proposed = 0
        attempt = 0
        t0 = time.monotonic()
        timed_out = False
        low_eff = False
        bar = None
        if tqdm:
            from tqdm import tqdm as _tqdm
            bar = _tqdm(total=n, desc="sampling", unit="seq")

        try:
            while len(accepted_idx) < n:
                attempt += 1
                # Allocate this batch across components by sampling counts
                # from Multinomial(n_batch, weights). Draw the full batch and
                # accumulate accepted sequences without truncating mid-batch,
                # so per-component allocation stays unbiased.
                counts = rng.multinomial(n_batch, self.weights)
                n_proposed += n_batch
                for m in np.where(counts > 0)[0]:
                    idx, phis = self._draw_component(m, int(counts[m]), rng)
                    if accept_batch is not None:
                        mask = accept_batch(phis)
                        idx, phis = idx[mask], phis[mask]
                    for row, p in zip(idx, phis):
                        if accept is not None and not accept(p):
                            continue
                        if accept_prob is not None:
                            a = float(accept_prob(p))
                            if not 0 <= a <= 1:
                                raise ValueError(f"Acceptance probability {a} outside [0, 1].")
                            if rng.random() >= a:
                                continue
                        accepted_idx.append(row)
                        accepted_phis.append(p)
                if bar is not None:
                    bar.n = min(len(accepted_idx), n)
                    bar.refresh()
                # Stop if the wall-clock budget is spent (checked after the
                # batch, so a batch in progress always finishes).
                if (time_budget_s is not None
                        and time.monotonic() - t0 >= time_budget_s):
                    timed_out = True
                    break
                # Stop if the target looks infeasible: the running acceptance
                # rate has fallen below the floor. Checked after a full batch
                # (n_proposed > 0), so a hard-but-nonzero target still gets one
                # honest batch before we judge it. min_efficiency is None
                # disables this, so sampling loops until n are met.
                if (min_efficiency is not None
                        and len(accepted_idx) < n
                        and len(accepted_idx) / n_proposed < min_efficiency):
                    low_eff = True
                    break
        finally:
            if bar is not None:
                bar.close()

        if n_proposed > 0:
            self.last_efficiency = len(accepted_idx) / n_proposed

        self.last_proposed = n_proposed
        self.last_accepted = len(accepted_idx)

        if len(accepted_idx) < n:
            import warnings
            elapsed = time.monotonic() - t0
            reason = ("efficiency below min_efficiency" if low_eff
                      else "time budget exceeded" if timed_out
                      else "sampling stopped short")
            warnings.warn(
                f"requested {n} sequences but only {len(accepted_idx)} "
                f"accepted ({reason}: {attempt} attempt(s), "
                f"{n_proposed} proposals, {elapsed:.2f}s, efficiency "
                f"{self.last_efficiency:.2e}); returning the short library. "
                f"Lower min_efficiency, increase time_budget_s/batch_size, or "
                f"relax the target.",
                stacklevel=2,
            )

        # Subsample uniformly to size min(n, accepted) so we don't bias
        # toward whichever components happened to be drawn first.
        keep = min(n, len(accepted_idx))
        pick = rng.permutation(len(accepted_idx))[:keep]
        indices = (np.array([accepted_idx[i] for i in pick], dtype=np.intp)
                   if keep else np.empty((0, self._L), dtype=np.intp))
        phis = np.array([accepted_phis[i] for i in pick], dtype=float)
        return self._library(indices, phis)

    # ------------------------------------------------------------------
    def _library(self, indices, phis):
        """Assemble a Library from an (n, L) index matrix and its traits."""
        if indices.shape[0] == 0:
            phis = (np.zeros(0) if not self._multi
                    else np.zeros((0, self.K)))
        return Library(
            sequences=self.factors.strings(indices),
            phi=phis,
            levels=self.factors.levels_of(indices),
            indices=indices,
        )

    # ------------------------------------------------------------------
    def _draw_component(self, m, n, rng):
        """Draw ``n`` objects from component ``m``, as level indices."""
        probs = self._probs[m]  # (L, C)
        indices = draw_indices(probs, n, rng)
        if not self._multi:
            return indices, trait_values(self.thetas, indices)
        phi_matrix = np.zeros((n, self.K))
        for k in range(self.K):
            phi_matrix[:, k] = trait_values(self.thetas[k], indices)
        return indices, phi_matrix
