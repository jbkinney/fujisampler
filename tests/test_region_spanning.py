"""Tests for ``RegionSpanningSampler`` (region-spanning sampling)."""

import numpy as np
import pytest

from fujisampler import Landscape, RegionSpanningSampler, load_lac


@pytest.fixture
def ls2():
    rng = np.random.default_rng(1)
    return Landscape(thetas=[rng.standard_normal((8, 4)),
                             rng.standard_normal((8, 4))], alphabet="dna")


class TestConstruction:
    def test_none_landscape_errors(self):
        with pytest.raises(ValueError, match="landscape= is required"):
            RegionSpanningSampler(landscape=None, targets=np.array([0.0]))

    def test_requires_region_or_targets(self):
        ls, _ = load_lac()
        with pytest.raises(ValueError, match="region.*or explicit"):
            RegionSpanningSampler(landscape=ls)

    def test_explicit_targets_k1(self):
        ls, _ = load_lac()
        tg = np.linspace(-2, 2, 10)
        s = RegionSpanningSampler(landscape=ls, targets=tg)
        np.testing.assert_allclose(s.targets, tg)

    def test_targets_k2_shape(self, ls2):
        with pytest.raises(ValueError, match="shape"):
            RegionSpanningSampler(landscape=ls2, targets=np.array([0.0, 1.0, 2.0]))


class TestPlacement:
    def test_adaptive_grid_1d_places_targets(self):
        ls, _ = load_lac()
        s = RegionSpanningSampler(landscape=ls, region=(ls.phi_min, ls.phi_max),
                                  method="adaptive_grid_1d", relative_spacing=1.5)
        assert len(s.targets) == 28

    def test_grid_k2_auto(self, ls2):
        region = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
        s = RegionSpanningSampler(landscape=ls2, region=region, method="grid",
                                  spacing=0.5)
        assert s.targets.ndim == 2 and s.targets.shape[1] == 2
        assert len(s.targets) > 0

    def test_grid_k2_box_is_not_derived_from_region(self, ls2):
        """For K=2 the region only *filters*: the grid box still defaults to
        the achievable bounding box, so the lattice can dwarf the region and
        max_num_gridpoints fires on the lattice, not the kept points.
        phi_low/phi_high pass through placement_kw to restrict it."""
        region = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
        with pytest.raises(ValueError, match="max_num_gridpoints"):
            RegionSpanningSampler(landscape=ls2, region=region, method="grid",
                                  spacing=0.5, max_num_gridpoints=100)
        s = RegionSpanningSampler(landscape=ls2, region=region, method="grid",
                                  spacing=0.5, max_num_gridpoints=100,
                                  phi_low=[-1.0, -1.0], phi_high=[1.0, 1.0])
        assert s.targets.shape == (9, 2)

    def test_bridson_auto_seeds_phi_init(self, ls2):
        region = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
        s = RegionSpanningSampler(landscape=ls2, region=region,
                                  method="bridson", spacing=0.5, seed=0)
        assert len(s.targets) > 0


class TestSampling:
    def test_approximately_uniform_k1(self):
        """Adaptive grid + deconvolution gives an approximately flat density."""
        ls, _ = load_lac()
        s = RegionSpanningSampler(landscape=ls, region=(ls.phi_min, ls.phi_max),
                                  method="adaptive_grid_1d", relative_spacing=1.5)
        lib = s.sample(100_000, seed=42)
        # Histogram over the bulk should be roughly flat: the std of bin
        # heights well below the mean height.
        counts, _ = np.histogram(lib.phi, bins=20,
                                 range=(ls.phi_min, ls.phi_max))
        dens = counts / counts.sum()
        assert dens.std() < 0.5 * dens.mean()

    def test_region_membership_k2(self, ls2):
        region = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
        s = RegionSpanningSampler(landscape=ls2, region=region, method="grid",
                                  spacing=0.5)
        lib = s.sample(2000, seed=0, batch_size=10000)
        assert np.all((lib.phi >= -1.0 - 1e-9) & (lib.phi <= 1.0 + 1e-9))


class TestAcceptanceProb:
    """Sculpting the trait distribution via the acceptance_prob rejection
    filter. Unlike the deconvolved mixture weights, rejection is not
    bandwidth-limited, so it reproduces features far sharper than the
    tilted-component width."""

    def test_none_matches_plain_uniform(self):
        """acceptance_prob=None reproduces the sampler without acceptance_prob exactly."""
        ls, _ = load_lac()
        kw = dict(region=(-3.0, 2.0), method="adaptive_grid_1d",
                  relative_spacing=0.5)
        a = RegionSpanningSampler(landscape=ls, **kw).sample(20_000, seed=7).phi
        b = RegionSpanningSampler(landscape=ls, acceptance_prob=None,
                                  **kw).sample(20_000, seed=7).phi
        np.testing.assert_array_equal(a, b)

    def test_sin2_two_periods_resolved(self):
        """A 2-period sin^2 over a width-5 interval is reproduced with a large
        peak/trough ratio -- the case deconvolution washed out flat (ratio
        ~1.2). This is the regression test for the bandwidth fix."""
        ls, _ = load_lac()
        a, b = -3.0, 2.0
        peak = 1.35  # global max of 0.35 + sin^2

        def ap(phi):
            u = (np.asarray(phi) - a) / (b - a)
            return (0.35 + np.sin(2 * (2 * np.pi) * u) ** 2) / peak

        s = RegionSpanningSampler(landscape=ls, region=(a, b),
                                  method="adaptive_grid_1d",
                                  relative_spacing=0.5, acceptance_prob=ap)
        phi = s.sample(60_000, seed=2).phi
        counts, _ = np.histogram(phi, bins=50, range=(a, b), density=True)
        assert counts.max() / max(counts.min(), 1e-9) > 3.0

    def test_triangular_ramp_k1(self):
        """A linear ramp acceptance_prob yields a monotonically rising density."""
        ls, _ = load_lac()
        lo, hi = 0.0, ls.phi_max

        def ap(phi):
            return (np.asarray(phi) - lo) / (hi - lo)

        s = RegionSpanningSampler(landscape=ls, region=(lo, hi),
                                  method="adaptive_grid_1d",
                                  relative_spacing=0.5, acceptance_prob=ap)
        phi = s.sample(60_000, seed=3).phi
        counts, _ = np.histogram(phi, bins=6, range=(lo, hi))
        # Density rises left-to-right: last bin well above the first.
        assert counts[-1] > 2 * counts[0]

    def test_out_of_bounds_raises(self):
        ls, _ = load_lac()
        for bad in (lambda p: np.asarray(p) * 0 + 1.5,
                    lambda p: np.asarray(p) * 0 - 0.1):
            s = RegionSpanningSampler(landscape=ls, region=(-3.0, 2.0),
                                      method="adaptive_grid_1d",
                                      relative_spacing=0.5, acceptance_prob=bad)
            with pytest.raises(ValueError, match=r"outside \[0, 1\]"):
                s.sample(100, seed=1)

    def test_acceptance_prob_k2(self, ls2):
        """acceptance_prob receives an (n, K) array for multi-trait and sculpts."""
        region = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
        seen = {}

        def ap(phi):
            phi = np.atleast_2d(np.asarray(phi, dtype=float))
            seen["shape"] = phi.shape
            # Keep only the upper-right quadrant (prob 1 there, else 0).
            return ((phi[:, 0] > 0) & (phi[:, 1] > 0)).astype(float)

        s = RegionSpanningSampler(landscape=ls2, region=region, method="grid",
                                  spacing=0.5, acceptance_prob=ap)
        lib = s.sample(500, seed=0, batch_size=20000)
        assert seen["shape"][1] == 2
        assert np.all((lib.phi[:, 0] > -1e-9) & (lib.phi[:, 1] > -1e-9))


class TestDeconvolve:
    TARGETS = [-1.0, 0.0, 0.5, 1.0]

    @pytest.fixture
    def ls1(self):
        rng = np.random.default_rng(0)
        return Landscape(theta=rng.standard_normal((8, 4)), alphabet="dna")

    def test_no_deconvolve_gives_equal_weights(self, ls1):
        s = RegionSpanningSampler(landscape=ls1, targets=self.TARGETS,
                                  deconvolve=False)
        assert np.allclose(s.weights, 1.0 / len(self.TARGETS))

    def test_deconvolve_generally_not_equal(self, ls1):
        s = RegionSpanningSampler(landscape=ls1, targets=self.TARGETS)
        assert not np.allclose(s.weights, 1.0 / len(self.TARGETS))

    def test_no_deconvolve_samples_end_to_end(self, ls1):
        s = RegionSpanningSampler(landscape=ls1, targets=self.TARGETS,
                                  deconvolve=False)
        assert s.sample(40, seed=0).phi.shape == (40,)

    def test_factory_forwards_deconvolve(self, ls1):
        s = ls1.region_spanning_sampler(targets=self.TARGETS, deconvolve=False)
        assert np.allclose(s.weights, 1.0 / len(self.TARGETS))
