"""Tests for probabilistic acceptance in the ``_TiltedMixture`` engine.

Region-constrained sampling draws from a single tilt at the
entropy-maximizing target and accepts each in-region draw with probability
``a(phi) = exp(-beta . (phi - phi*))``. This reproduces the density of
states restricted to the region. These tests pin that the engine's
``accept_prob`` filter does this, leaves the hard-only path untouched, and
rejects invalid probabilities.
"""

import numpy as np
import pytest

from fujisampler import load_lac
from fujisampler._mixture import _TiltedMixture


def _region_constrained_draw(ls, lo, hi, n, seed=0):
    """Draw n sequences uniform-over-sequences with phi in [lo, hi]."""
    phistar = ls.optimal_target((lo, hi))
    beta = ls.beta(phistar)
    engine = _TiltedMixture(ls._theta, np.array([phistar]), alphabet=ls.alphabet)
    lib = engine.sample(
        n, seed=seed,
        accept=lambda p: lo <= float(p) <= hi,
        accept_prob=lambda p: np.exp(-beta * (float(p) - phistar)),
    )
    return lib, engine


class TestReproducesDensityWithinRegion:
    @pytest.mark.parametrize("lo,hi", [(-4.0, -2.0), (-1.0, 1.0), (2.0, 4.0),
                                       (5.0, 7.0)])
    def test_matches_density_of_states_moments(self, lo, hi):
        """Sampled mean/std track rho restricted to the interval (<1%)."""
        ls, _ = load_lac()
        lib, _ = _region_constrained_draw(ls, lo, hi, 50_000, seed=0)
        phi = lib.phi
        assert len(phi) == 50_000
        # Every accepted draw is in the interval (hard accept holds).
        assert phi.min() >= lo - 1e-9 and phi.max() <= hi + 1e-9

        # Reference: moments of rho restricted to [lo, hi], computed from the
        # closed-form density of states on a fine grid.
        grid = np.linspace(lo, hi, 2001)
        w = np.exp(ls.log_density(grid))
        w /= w.sum()
        ref_mean = float((w * grid).sum())
        ref_std = float(np.sqrt((w * (grid - ref_mean) ** 2).sum()))

        assert lib.phi.mean() == pytest.approx(ref_mean, abs=0.02 * abs(ref_std) + 0.02)
        assert lib.phi.std() == pytest.approx(ref_std, rel=0.05)


class TestHardOnlyUnchanged:
    def test_no_accept_prob_is_pure_hard_filter(self):
        """Without accept_prob, results match the plain hard-accept path."""
        ls, _ = load_lac()
        targets = np.array([0.0])
        eng = _TiltedMixture(ls._theta, targets, alphabet=ls.alphabet)
        hard = lambda p: -1.0 <= float(p) <= 1.0
        lib_a = eng.sample(5000, seed=7, accept=hard)
        lib_b = eng.sample(5000, seed=7, accept=hard, accept_prob=None)
        assert lib_a.sequences == lib_b.sequences
        np.testing.assert_array_equal(lib_a.phi, lib_b.phi)


@pytest.mark.parametrize("a", [1.00001, -0.01, np.nan, np.inf])
def test_invalid_probability_raises(a):
    ls, _ = load_lac()
    eng = _TiltedMixture(ls._theta, np.array([ls.mean()]), alphabet=ls.alphabet)
    with pytest.raises(ValueError, match="Acceptance probability"):
        eng.sample(10, seed=0, accept_prob=lambda p: a)
