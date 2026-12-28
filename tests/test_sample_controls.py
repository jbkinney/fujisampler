"""Tests for ``sample()`` controls shared by all three sampler classes:
return shapes, the efficiency floor, batching, time budget, and seeding."""

import warnings

import numpy as np
import pytest

from fujisampler import (Landscape, Library, MeanConstrainedSampler,
                         RegionConstrainedSampler, RegionSpanningSampler)


@pytest.fixture
def ls1():
    rng = np.random.default_rng(0)
    return Landscape(theta=rng.standard_normal((8, 4)), alphabet="dna")


@pytest.fixture
def ls2():
    rng = np.random.default_rng(1)
    return Landscape(thetas=[rng.standard_normal((8, 4)),
                             rng.standard_normal((8, 4))], alphabet="dna")


def _low_yield(ls1):
    # A narrow region away from the bulk: most proposals are rejected, so the
    # acceptance rate is low but nonzero.
    return RegionConstrainedSampler(landscape=ls1, region=(1.45, 1.55))


class TestSampleShapes:
    def test_mean_constrained_k1(self, ls1):
        res = MeanConstrainedSampler(landscape=ls1, target=0.0).sample(50, seed=0)
        assert isinstance(res, Library)
        assert len(res.sequences) == 50 and res.phi.shape == (50,)
        assert all(len(seq) == 8 for seq in res.sequences)

    def test_mean_constrained_k2(self, ls2):
        s = MeanConstrainedSampler(landscape=ls2, target=[0.0, 0.0])
        assert s.sample(30, seed=0).phi.shape == (30, 2)

    def test_region_spanning_k1(self, ls1):
        s = RegionSpanningSampler(landscape=ls1, targets=[-1.0, 0.0, 1.0])
        res = s.sample(40, seed=0)
        assert len(res.sequences) == 40 and res.phi.shape == (40,)

    def test_region_spanning_k2(self, ls2):
        T = np.array([[0.0, 0.0], [0.3, -0.3]])
        s = RegionSpanningSampler(landscape=ls2, targets=T)
        assert s.sample(30, seed=0).phi.shape == (30, 2)


class TestEfficiencyAndBatching:
    def test_no_floor_returns_exactly_n(self, ls1):
        res = _low_yield(ls1).sample(40, seed=0)
        assert len(res.sequences) == 40
        assert np.all((res.phi >= 1.45) & (res.phi <= 1.55))

    def test_low_efficiency_aborts_warns_and_returns(self, ls1):
        s = _low_yield(ls1)
        with pytest.warns(UserWarning):
            res = s.sample(5000, seed=0, min_efficiency=0.9, batch_size=1000)
        assert len(res.sequences) < 5000
        assert res.phi.shape[0] == len(res.sequences)

    def test_batch_fills_no_warning(self, ls1):
        # No filtering: every proposal is accepted, so no floor can trip.
        s = MeanConstrainedSampler(landscape=ls1, target=0.0)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            res = s.sample(50, seed=0, min_efficiency=0.5, batch_size=100)
        assert len(res.sequences) == 50

    def test_time_budget_short_warns_and_returns(self, ls1):
        s = _low_yield(ls1)
        with pytest.warns(UserWarning):
            res = s.sample(5000, seed=0, batch_size=1000, time_budget_s=0.0)
        assert len(res.sequences) < 5000

    def test_last_efficiency_set(self, ls1):
        s = MeanConstrainedSampler(landscape=ls1, target=0.0)
        assert np.isnan(s.last_efficiency)
        s.sample(50, seed=0)
        assert 0.0 < s.last_efficiency <= 1.0

    def test_tqdm_runs(self, ls1):
        s = MeanConstrainedSampler(landscape=ls1, target=0.0)
        assert len(s.sample(30, seed=0, tqdm=True).sequences) == 30


class TestSeed:
    def test_seed_reproducible(self, ls1):
        s = MeanConstrainedSampler(landscape=ls1, target=0.0)
        assert s.sample(20, seed=7).sequences == s.sample(20, seed=7).sequences
