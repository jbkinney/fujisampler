"""Tests for ``Landscape``: density of states, geometry, target placement,
sequence evaluation, and alphabet handling."""

import numpy as np
import pytest

from fujisampler import Landscape, MeanConstrainedSampler, RegionSpanningSampler


# --------------------------------------------------------------------------
# Fixtures: small synthetic additive landscapes.
# --------------------------------------------------------------------------
@pytest.fixture
def theta1():
    """A single-trait (L=8, C=4) landscape with a comfortable phi range."""
    rng = np.random.default_rng(0)
    return rng.standard_normal((8, 4))


@pytest.fixture
def thetas2():
    """A two-trait (K=2) landscape, each (L=8, C=4)."""
    rng = np.random.default_rng(1)
    return [rng.standard_normal((8, 4)), rng.standard_normal((8, 4))]


def phi_range(theta):
    return float(theta.min(axis=1).sum()), float(theta.max(axis=1).sum())


# --------------------------------------------------------------------------
# Density-of-states via Landscape: scalar/array (K=1), vector/batched (K=2).
# --------------------------------------------------------------------------
class TestDensityOfStates:
    def test_k1_scalar(self, theta1):
        val = Landscape(alphabet='dna', theta=theta1).log_density(0.0)
        assert np.isscalar(val) and np.isfinite(val)

    def test_k1_array(self, theta1):
        vals = Landscape(alphabet='dna', theta=theta1).log_density([0.0, 1.0, -1.0])
        assert vals.shape == (3,)

    def test_k2_vector(self, thetas2):
        val = Landscape(alphabet='dna', thetas=thetas2).log_density([0.0, 0.0])
        assert np.isscalar(val) and np.isfinite(val)

    def test_k2_batched(self, thetas2):
        vals = Landscape(alphabet='dna', thetas=thetas2).log_density([[0.0, 0.0], [0.3, -0.3]])
        assert vals.shape == (2,)

    def test_density_is_exp_log_density(self, theta1):
        d = Landscape(alphabet='dna', theta=theta1)
        assert np.isclose(d.density(0.0), np.exp(d.log_density(0.0)))


# --------------------------------------------------------------------------
# Landscape object: model fixed at construction, methods take only phi.
# --------------------------------------------------------------------------
class TestLandscape:
    def test_construct_k(self, theta1, thetas2):
        assert Landscape(alphabet='dna', theta=theta1).K == 1
        assert Landscape(alphabet='dna', thetas=thetas2).K == 2

    def test_requires_exactly_one_theta(self, theta1, thetas2):
        with pytest.raises(ValueError, match="exactly one of `theta`"):
            Landscape(alphabet='dna', theta=theta1, thetas=thetas2)
        with pytest.raises(ValueError, match="exactly one of `theta`"):
            Landscape()

    def test_keyword_only(self, theta1):
        with pytest.raises(TypeError):
            Landscape(theta1)  # type: ignore[misc]

    def test_k1_methods(self, theta1):
        d = Landscape(alphabet='dna', theta=theta1)
        assert d.density(0.0) >= 0
        assert np.isfinite(d.log_density(0.0))
        assert np.isfinite(d.beta(0.0))
        assert d.sigma(0.0) > 0
        assert d.covariance(0.0) > 0
        assert d.phi_min < d.phi_max

    def test_k1_phi_array(self, theta1):
        d = Landscape(alphabet='dna', theta=theta1)
        assert d.log_density([0.0, 1.0]).shape == (2,)

    def test_contains(self, theta1):
        d = Landscape(alphabet='dna', theta=theta1)
        assert d.contains(0.0)
        assert not d.contains(1e6)

    def test_k1_boundary(self, theta1):
        d = Landscape(alphabet='dna', theta=theta1)
        b = d.boundary()
        assert b.shape == (2,)
        assert b[0] == d.phi_min and b[1] == d.phi_max
        phis, seqs = d.boundary(return_seqs=True)
        assert len(seqs) == 2 and all(len(s) == theta1.shape[0] for s in seqs)

    def test_k2_methods(self, thetas2):
        d = Landscape(alphabet='dna', thetas=thetas2)
        assert np.isfinite(d.log_density([0.0, 0.0]))
        assert np.shape(d.covariance([0.0, 0.0])) == (2, 2)
        assert d.contains([0.0, 0.0])

    def test_mean_k1(self, theta1):
        d = Landscape(alphabet='dna', theta=theta1)
        m = d.mean()
        assert isinstance(m, float)
        # beta=0 mean = per-position alphabet average summed over positions.
        assert np.isclose(m, theta1.mean(axis=1).sum())
        # ...which matches the empirical mean of many random sequences.
        rng = np.random.default_rng(0)
        L, C = theta1.shape
        idx = rng.integers(0, C, size=(50_000, L))
        emp = theta1[np.arange(L)[None, :], idx].sum(axis=1).mean()
        assert np.isclose(m, emp, atol=0.05)

    def test_mean_k2(self, thetas2):
        d = Landscape(alphabet='dna', thetas=thetas2)
        m = d.mean()
        assert m.shape == (2,)
        assert np.allclose(m, [t.mean(axis=1).sum() for t in thetas2])

    def test_k2_boundary(self, thetas2):
        d = Landscape(alphabet='dna', thetas=thetas2)
        b = d.boundary()
        assert b.ndim == 2 and b.shape[1] == 2
        phis, seqs = d.boundary(return_seqs=True)
        assert len(seqs) == len(phis)

    def test_sigma_blocked_for_k2(self, thetas2):
        d = Landscape(alphabet='dna', thetas=thetas2)
        with pytest.raises(ValueError, match="single-trait"):
            d.sigma([0.0, 0.0])


# --------------------------------------------------------------------------
# Target placement: Landscape.place_targets(method=...).
# --------------------------------------------------------------------------
class TestPlacement:
    # --- dispatcher guards ---
    def test_unknown_method_raises(self, theta1):
        d = Landscape(alphabet='dna', theta=theta1)
        with pytest.raises(ValueError, match="valid methods"):
            d.place_targets(method='bogus')

    # --- adaptive_grid_1d (K=1 only) ---
    def test_adaptive_grid_1d_k1(self, theta1):
        d = Landscape(alphabet='dna', theta=theta1)
        t = d.place_targets(method='adaptive_grid_1d', relative_spacing=0.5)
        assert t.ndim == 1 and len(t) > 1
        assert np.all(np.diff(t) > 0)                       # increasing
        assert d.phi_min <= t.min() and t.max() <= d.phi_max

    def test_adaptive_grid_1d_constraint(self, theta1):
        d = Landscape(alphabet='dna', theta=theta1)
        t = d.place_targets(method='adaptive_grid_1d',
                            relative_spacing=0.5, constraint=lambda p: p > 0)
        assert np.all(t > 0)

    def test_adaptive_grid_1d_blocked_for_k2(self, thetas2):
        d = Landscape(alphabet='dna', thetas=thetas2)
        with pytest.raises(ValueError, match="single-trait"):
            d.place_targets(method='adaptive_grid_1d')

    # --- grid (any K) ---
    def test_grid_k1(self, theta1):
        d = Landscape(alphabet='dna', theta=theta1)
        t = d.place_targets(method='grid', spacing=1.0)
        assert t.ndim == 1 and len(t) > 1
        assert np.all(np.diff(t) > 0)                       # increasing
        # Strict interior: the walk stops before reaching either endpoint.
        assert d.phi_min < t.min() and t.max() < d.phi_max

    def test_grid_k1_midpoint_anchored(self, theta1):
        """The 1-D uniform rule: anchored at the box midpoint, exact
        absolute step, symmetric, odd count, and maximal."""
        d = Landscape(alphabet='dna', theta=theta1)
        delta = 1.0
        t = d.place_targets(method='grid', spacing=delta)
        mid = 0.5 * (d.phi_min + d.phi_max)
        assert len(t) == 13                     # 2*6 + 1 for this fixture
        assert len(t) % 2 == 1                  # always odd
        np.testing.assert_allclose(t[len(t) // 2], mid)    # midpoint is a target
        np.testing.assert_allclose(np.diff(t), delta)      # exact spacing
        np.testing.assert_allclose(t + t[::-1], 2 * mid)   # symmetric about mid
        # Maximal: one more step either way would reach or leave the box.
        assert t[0] - delta <= d.phi_min and d.phi_max <= t[-1] + delta

    def test_grid_k1_no_endpoint_drift(self, theta1):
        """spacing an exact divisor of the half-width: the outermost step
        lands exactly on an endpoint and must be excluded on BOTH sides, so
        the count stays odd (2*j - 1) and symmetric. An accumulating
        ``phi += Delta`` walk gets this wrong by one point on one side,
        yielding an asymmetric even-length grid.
        """
        d = Landscape(alphabet='dna', theta=theta1)
        half = 0.5 * (d.phi_max - d.phi_min)
        for j in (2, 3, 4, 5, 6, 7):
            t = d.place_targets(method='grid', spacing=half / j)
            assert len(t) == 2 * j - 1
            assert d.phi_min < t[0] and t[-1] < d.phi_max
            np.testing.assert_allclose(t + t[::-1], d.phi_min + d.phi_max)

    def test_grid_k1_single_point_when_spacing_large(self, theta1):
        """spacing >= half the box width leaves only the box midpoint."""
        d = Landscape(alphabet='dna', theta=theta1)
        width = d.phi_max - d.phi_min
        for spacing in (0.5 * width, 2.0 * width):
            with pytest.warns(UserWarning, match="at least half the box"):
                t = d.place_targets(method='grid', spacing=spacing)
            assert t.shape == (1,)
            np.testing.assert_allclose(t[0], 0.5 * (d.phi_min + d.phi_max))

    def test_grid_k2(self, thetas2):
        d = Landscape(alphabet='dna', thetas=thetas2)
        t = d.place_targets(method='grid', spacing=1.0)
        assert t.ndim == 2 and t.shape[1] == 2
        assert all(d.contains(p) for p in t)                # all achievable

    def test_grid_k2_is_cartesian_product(self, thetas2):
        """The per-axis rule is applied independently: every kept point's
        k-th coordinate sits on axis k's own midpoint-anchored lattice."""
        d = Landscape(alphabet='dna', thetas=thetas2)
        delta = 1.0
        t = d.place_targets(method='grid', spacing=delta)
        assert len(t) == 129                    # 13 x 13 lattice, 129 kept
        for k in range(2):
            lo = thetas2[k].min(axis=1).sum()
            hi = thetas2[k].max(axis=1).sum()
            j = (t[:, k] - 0.5 * (lo + hi)) / delta
            np.testing.assert_allclose(j, np.round(j), atol=1e-9)
            assert lo < t[:, k].min() and t[:, k].max() < hi

    def test_grid_constraint(self, thetas2):
        d = Landscape(alphabet='dna', thetas=thetas2)
        t = d.place_targets(method='grid', spacing=1.0,
                            constraint=lambda p: p[0] > 0.0)
        assert len(t) and np.all(t[:, 0] > 0.0)

    def test_grid_requires_spacing(self, theta1):
        d = Landscape(alphabet='dna', theta=theta1)
        with pytest.raises(ValueError, match=r"requires `spacing`"):
            d.place_targets(method='grid')

    def test_grid_rejects_num_gridpoints(self, theta1):
        """`num_gridpoints` was removed; a stale call fails loudly."""
        d = Landscape(alphabet='dna', theta=theta1)
        with pytest.raises(TypeError, match="num_gridpoints"):
            d.place_targets(method='grid', spacing=1.0, num_gridpoints=5)

    def test_grid_max_num_gridpoints_k1(self, theta1):
        d = Landscape(alphabet='dna', theta=theta1)
        with pytest.raises(ValueError, match="max_num_gridpoints") as e:
            d.place_targets(method='grid', spacing=0.001,
                            max_num_gridpoints=1000)
        msg = str(e.value)
        assert "12,699" in msg                        # projected lattice size
        assert "spacing" in msg and "phi_low" in msg  # names the fixes

    def test_grid_max_num_gridpoints_default(self, theta1):
        """The projected size is closed-form, so an absurd spacing raises
        immediately instead of enumerating ~1.3M achievability solves."""
        d = Landscape(alphabet='dna', theta=theta1)
        with pytest.raises(ValueError, match="1,269,863"):
            d.place_targets(method='grid', spacing=1e-5)

    def test_grid_max_num_gridpoints_k2_breakdown(self, thetas2):
        d = Landscape(alphabet='dna', thetas=thetas2)
        with pytest.raises(ValueError, match="max_num_gridpoints") as e:
            d.place_targets(method='grid', spacing=1.0,
                            max_num_gridpoints=100)
        msg = str(e.value)
        assert "169" in msg and "13 x 13" in msg      # total + per-axis

    def test_grid_max_num_gridpoints_overridable(self, thetas2):
        """The guard is on the pre-filter lattice (169), not the kept points."""
        d = Landscape(alphabet='dna', thetas=thetas2)
        t = d.place_targets(method='grid', spacing=1.0,
                            max_num_gridpoints=169)
        assert t.shape == (129, 2)
        assert all(d.contains(p) for p in t)

    def test_grid_warns_when_everything_filtered_out(self, theta1):
        """An empty result would otherwise surface far downstream as an
        opaque 'targets must contain at least one point'."""
        d = Landscape(alphabet='dna', theta=theta1)
        with pytest.warns(UserWarning, match="rejected by the constraint"):
            t = d.place_targets(method='grid', spacing=1.0,
                                constraint=lambda p: p > 1e9)
        assert t.shape == (0,)

    # --- bridson (any K) ---
    def test_bridson_k1_shape(self, theta1):
        d = Landscape(alphabet='dna', theta=theta1)
        t = d.place_targets(method='bridson', spacing=1.0, phi_init=0.0)
        assert t.ndim == 1                                   # (M,), not (M,1)
        assert np.isclose(t[0], 0.0)

    def test_bridson_k2_shape(self, thetas2):
        d = Landscape(alphabet='dna', thetas=thetas2)
        t = d.place_targets(method='bridson', spacing=2.0,
                            phi_init=[0.0, 0.0], seed=0)
        assert t.ndim == 2 and t.shape[1] == 2

    def test_bridson_constraint(self, thetas2):
        d = Landscape(alphabet='dna', thetas=thetas2)
        t = d.place_targets(method='bridson', spacing=2.0,
                            phi_init=[0.0, 0.0],
                            constraint=lambda p: p[0] > -2.0, seed=0)
        assert np.all(t[:, 0] > -2.0)

    def test_bridson_requires_phi_init(self, theta1):
        d = Landscape(alphabet='dna', theta=theta1)
        with pytest.raises(ValueError, match="requires `phi_init`"):
            d.place_targets(method='bridson', spacing=1.0)

    def test_bridson_time_budget_truncates(self, thetas2):
        # A tiny wall-clock budget returns fewer points than an uncapped run.
        d = Landscape(alphabet='dna', thetas=thetas2)
        full = d.place_targets(method='bridson', spacing=2.0,
                               phi_init=[0.0, 0.0], seed=0)
        capped = d.place_targets(method='bridson', spacing=2.0,
                                 phi_init=[0.0, 0.0], time_budget_s=1e-6,
                                 seed=0)
        assert len(capped) < len(full)
        assert len(capped) >= 1                  # always keeps the seed

    # --- adaptive_bridson (K>=2 only) ---
    def test_adaptive_bridson_k2_shape(self, thetas2):
        d = Landscape(alphabet='dna', thetas=thetas2)
        t = d.place_targets(method='adaptive_bridson',
                            phi_init=[0.0, 0.0], relative_spacing=1.0,
                            time_budget_s=0.2, seed=0)
        assert t.ndim == 2 and t.shape[1] == 2
        assert np.allclose(t[0], [0.0, 0.0])                # seed is first

    def test_adaptive_bridson_resolution(self, thetas2):
        d = Landscape(alphabet='dna', thetas=thetas2)
        t = d.place_targets(method='adaptive_bridson',
                            phi_init=[0.0, 0.0], relative_spacing=1.0,
                            resolution=0.5, time_budget_s=0.2, seed=0)
        assert t.ndim == 2 and t.shape[1] == 2

    def test_adaptive_bridson_constraint(self, thetas2):
        d = Landscape(alphabet='dna', thetas=thetas2)
        t = d.place_targets(method='adaptive_bridson',
                            phi_init=[0.0, 0.0], relative_spacing=1.0,
                            constraint=lambda p: p[0] > -2.0,
                            time_budget_s=0.2, seed=0)
        assert np.all(t[:, 0] > -2.0)

    def test_adaptive_bridson_blocked_for_k1(self, theta1):
        d = Landscape(alphabet='dna', theta=theta1)
        with pytest.raises(ValueError, match="adaptive_grid_1d"):
            d.place_targets(method='adaptive_bridson', phi_init=0.0)

    # --- placement feeds the region-spanning sampler ---
    def test_placement_feeds_sampler(self, theta1, thetas2):
        d1 = Landscape(alphabet='dna', theta=theta1)
        RegionSpanningSampler(landscape=d1,
                              targets=d1.place_targets(method='adaptive_grid_1d'))
        d2 = Landscape(alphabet='dna', thetas=thetas2)
        T = d2.place_targets(method='bridson', spacing=2.0,
                             phi_init=[0.0, 0.0], seed=0)
        RegionSpanningSampler(landscape=d2, targets=T)


# --------------------------------------------------------------------------
# Landscape.evaluate: score sequence strings.
# --------------------------------------------------------------------------
class TestEvaluate:
    def test_seq_k1_matches_manual(self, theta1):
        land = Landscape(alphabet='dna', theta=theta1)   # L=8, C=4, alphabet ACGT
        s = "ACGTACGT"
        idx = [land.alphabet.index(c) for c in s]
        expected = float(theta1[np.arange(8), idx].sum())
        assert np.isclose(land.evaluate(seq=s), expected)

    def test_seqs_k1_shape(self, theta1):
        land = Landscape(alphabet='dna', theta=theta1)
        out = land.evaluate(seqs=["ACGTACGT", "TTTTAAAA", "GGGGCCCC"])
        assert out.shape == (3,)

    def test_seq_k2_returns_vector(self, thetas2):
        land = Landscape(alphabet='dna', thetas=thetas2)
        out = land.evaluate(seq="ACGTACGT")
        assert out.shape == (2,)

    def test_seqs_k2_shape(self, thetas2):
        land = Landscape(alphabet='dna', thetas=thetas2)
        out = land.evaluate(seqs=["ACGTACGT", "TTTTAAAA"])
        assert out.shape == (2, 2)

    def test_requires_exactly_one_arg(self, theta1):
        land = Landscape(alphabet='dna', theta=theta1)
        with pytest.raises(ValueError, match="exactly one of `seq`"):
            land.evaluate()
        with pytest.raises(ValueError, match="exactly one of `seq`"):
            land.evaluate(seq="ACGTACGT", seqs=["ACGTACGT"])

    def test_bad_length_errors(self, theta1):
        land = Landscape(alphabet='dna', theta=theta1)
        with pytest.raises(ValueError, match="length"):
            land.evaluate(seq="ACG")

    def test_bad_char_errors(self, theta1):
        land = Landscape(alphabet='dna', theta=theta1)
        with pytest.raises(ValueError, match="not in alphabet"):
            land.evaluate(seq="ACGTACGX")


# --------------------------------------------------------------------------
# Alphabet resolution and validation (Landscape owns the alphabet).
# --------------------------------------------------------------------------
class TestAlphabet:
    def test_named_dna(self, theta1):
        assert Landscape(alphabet='dna', theta=theta1).alphabet == list('ACGT')

    def test_named_protein_c20(self):
        rng = np.random.default_rng(0)
        theta = rng.standard_normal((6, 20))
        ls = Landscape(alphabet='protein', theta=theta)
        assert ls.alphabet == list('ACDEFGHIKLMNPQRSTVWY')
        lib = MeanConstrainedSampler(landscape=ls, target=0.0).sample(5, seed=0)
        assert all(len(seq) == 6 for seq in lib.sequences)
        assert all(c in 'ACDEFGHIKLMNPQRSTVWY' for seq in lib.sequences for c in seq)

    def test_named_protein_star_c21(self):
        rng = np.random.default_rng(0)
        theta = rng.standard_normal((6, 21))
        ls = Landscape(alphabet='protein*', theta=theta)
        assert ls.alphabet[-1] == '*' and len(ls.alphabet) == 21

    def test_required(self, theta1):
        with pytest.raises(ValueError, match="alphabet is required"):
            Landscape(theta=theta1)

    def test_unknown_name(self, theta1):
        with pytest.raises(ValueError, match="unknown alphabet name"):
            Landscape(alphabet='dnax', theta=theta1)

    def test_multichar_rejected(self, theta1):
        with pytest.raises(ValueError, match="single characters"):
            Landscape(alphabet=['A', 'C', 'GG', 'T'], theta=theta1)

    def test_wrong_length(self, theta1):
        with pytest.raises(ValueError, match="length 20 but C=4"):
            Landscape(alphabet='protein', theta=theta1)

    def test_explicit_list(self, theta1):
        ls = Landscape(alphabet=['W', 'X', 'Y', 'Z'], theta=theta1)
        lib = MeanConstrainedSampler(landscape=ls, target=0.0).sample(4, seed=0)
        assert all(c in 'WXYZ' for seq in lib.sequences for c in seq)
