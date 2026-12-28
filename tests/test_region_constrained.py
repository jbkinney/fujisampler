"""Tests for ``RegionConstrainedSampler`` (region-constrained sampling)."""

import numpy as np
import pytest

from fujisampler import Landscape, RegionConstrainedSampler, load_lac


@pytest.fixture
def ls2():
    rng = np.random.default_rng(1)
    return Landscape(thetas=[rng.standard_normal((8, 4)),
                             rng.standard_normal((8, 4))], alphabet="dna")


class TestConstruction:
    def test_none_landscape_errors(self):
        with pytest.raises(ValueError, match="landscape= is required"):
            RegionConstrainedSampler(landscape=None, region=(0.0, 1.0))

    def test_k1_auto_target(self):
        ls, _ = load_lac()
        s = RegionConstrainedSampler(landscape=ls, region=(5.0, 7.0))
        assert s.target == pytest.approx(5.0)
        assert s.beta == pytest.approx(5.46, abs=0.05)

    def test_k1_supplied_target(self):
        ls, _ = load_lac()
        s = RegionConstrainedSampler(landscape=ls, region=(5.0, 7.0), target=6.0)
        assert s.target == pytest.approx(6.0)
        assert s.beta == pytest.approx(ls.beta(6.0))

    def test_k1_rejects_callable_region(self):
        ls, _ = load_lac()
        with pytest.raises(ValueError, match="interval"):
            RegionConstrainedSampler(landscape=ls, region=lambda p: p > 5.0)


class TestSampling:
    @pytest.mark.parametrize("lo,hi", [(-4.0, -2.0), (-1.0, 1.0), (5.0, 7.0)])
    def test_reproduces_density_within_region(self, lo, hi):
        """Sampled moments track rho restricted to the interval."""
        ls, _ = load_lac()
        s = RegionConstrainedSampler(landscape=ls, region=(lo, hi))
        lib = s.sample(50_000, seed=0)
        assert lib.phi.min() >= lo - 1e-9 and lib.phi.max() <= hi + 1e-9

        grid = np.linspace(lo, hi, 2001)
        w = np.exp(ls.log_density(grid)); w /= w.sum()
        ref_mean = float((w * grid).sum())
        ref_std = float(np.sqrt((w * (grid - ref_mean) ** 2).sum()))
        assert lib.phi.mean() == pytest.approx(ref_mean, abs=0.03)
        assert lib.phi.std() == pytest.approx(ref_std, rel=0.06)

    def test_k2_region_membership(self, ls2):
        """Every accepted K=2 draw lies in the region."""
        region = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
        s = RegionConstrainedSampler(landscape=ls2, region=region)
        lib = s.sample(3000, seed=0, batch_size=15000)
        assert np.all((lib.phi >= -1.0 - 1e-9) & (lib.phi <= 1.0 + 1e-9))
        assert s.target.shape == (2,)
