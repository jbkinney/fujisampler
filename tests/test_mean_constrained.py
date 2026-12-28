"""Tests for ``MeanConstrainedSampler`` (mean-constrained sampling)."""

import numpy as np
import pytest

from fujisampler import Landscape, MeanConstrainedSampler, Library


@pytest.fixture
def ls1():
    rng = np.random.default_rng(0)
    return Landscape(theta=rng.standard_normal((8, 4)), alphabet="dna")


@pytest.fixture
def ls2():
    rng = np.random.default_rng(1)
    return Landscape(thetas=[rng.standard_normal((8, 4)),
                             rng.standard_normal((8, 4))], alphabet="dna")


class TestConstruction:
    def test_landscape_required(self):
        with pytest.raises(TypeError):
            MeanConstrainedSampler(target=0.0)        # missing landscape=

    def test_none_landscape_errors(self):
        with pytest.raises(ValueError, match="landscape= is required"):
            MeanConstrainedSampler(landscape=None, target=0.0)

    def test_k1_scalar_target(self, ls1):
        s = MeanConstrainedSampler(landscape=ls1, target=0.0)
        assert s.K == 1 and isinstance(s.target, float)
        assert isinstance(s.beta, float)

    def test_k2_vector_target(self, ls2):
        s = MeanConstrainedSampler(landscape=ls2, target=[0.0, 0.0])
        assert s.K == 2 and s.target.shape == (2,)
        assert s.beta.shape == (2,)

    def test_k1_vector_target_errors(self, ls1):
        with pytest.raises(ValueError, match="scalar"):
            MeanConstrainedSampler(landscape=ls1, target=[0.0, 0.0])

    def test_margin_not_accepted(self, ls1):
        with pytest.raises(TypeError):
            MeanConstrainedSampler(landscape=ls1, target=0.0, margin=0.1)


class TestSampling:
    def test_mean_matches_target_k1(self, ls1):
        s = MeanConstrainedSampler(landscape=ls1, target=1.0)
        lib = s.sample(20_000, seed=0)
        assert isinstance(lib, Library)
        assert lib.phi.mean() == pytest.approx(1.0, abs=0.05)

    def test_mean_matches_target_k2(self, ls2):
        target = np.array([0.5, -0.5])
        s = MeanConstrainedSampler(landscape=ls2, target=target)
        lib = s.sample(20_000, seed=0)
        np.testing.assert_allclose(lib.phi.mean(axis=0), target, atol=0.05)


class TestLandscapeFactories:
    def test_mean_constrained_factory(self, ls1):
        s = ls1.mean_constrained_sampler(target=0.0)
        assert isinstance(s, MeanConstrainedSampler)
        assert s.landscape is ls1

    def test_region_constrained_factory(self):
        from fujisampler import RegionConstrainedSampler, load_lac
        ls, _ = load_lac()
        s = ls.region_constrained_sampler(region=(5.0, 7.0))
        assert isinstance(s, RegionConstrainedSampler)
        assert s.target == pytest.approx(5.0)

    def test_region_spanning_factory(self):
        from fujisampler import RegionSpanningSampler, load_lac
        ls, _ = load_lac()
        s = ls.region_spanning_sampler(region=(ls.phi_min, ls.phi_max),
                                       method="adaptive_grid_1d",
                                       relative_spacing=1.5)
        assert isinstance(s, RegionSpanningSampler)
        assert len(s.targets) == 28
