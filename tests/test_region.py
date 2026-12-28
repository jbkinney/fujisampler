"""Region geometry, entropy maximization and exact sequence probabilities."""

from itertools import product

import numpy as np
import pytest

from fujisampler import Landscape, load_lac


@pytest.fixture
def square():
    # Each trait is the sum of two independent signs.
    x = np.array([[-1., 1.], [-1., 1.], [0., 0.], [0., 0.]])
    return Landscape(thetas=[x, x[::-1]], alphabet=["A", "B"])


@pytest.mark.parametrize("region", [(1, 0), (0, 0), (0, np.inf), (np.nan, 1), (1,)])
def test_invalid_interval(region):
    ls, _ = load_lac()
    with pytest.raises(ValueError, match="interval"):
        ls.optimal_target(region)


def test_interval():
    ls, _ = load_lac()
    m = ls.mean()
    for interval, optimum in [((m - 1, m + 1), m), ((m - 2, m - 1), m - 1),
                              ((m + 1, m + 2), m + 1)]:
        s = ls.region_constrained_sampler(region=interval)
        assert s.target == pytest.approx(optimum)
        assert s.delta == pytest.approx(0)
        assert s.region == interval
        assert s.contains(interval).all()
        assert not s.contains(interval[1] + 0.1)
    with pytest.raises(ValueError):
        ls.optimal_target((ls.phi_max, ls.phi_max + 1))


@pytest.mark.parametrize("region", [
    [(0, 0), (1, 0)], [(0, 0), (1, 1), (2, 2)],
    [(0, 0), (1, 1), (1, 0), (0, 1)], [(0, 0), (1, 1), (np.nan, 1)],
    [(lambda p: p[0], -1., 1.)], [1, 2, 3],
])
def test_invalid_polygon(square, region):
    with pytest.raises(ValueError, match="polygon"):
        square.optimal_target(region)


@pytest.mark.parametrize("vertices,expected", [
    ([(1, -1), (3, -1), (3, 1), (1, 1)], [1, 0]),
    ([(1, 0), (2, 2), (0, 1)], [0.5, 0.5]),
    ([(1, 1), (3, 1), (1, 3)], [1, 1]),
])
def test_edge_and_vertex_optima(square, vertices, expected):
    for region in [vertices, vertices[::-1], vertices + vertices[:1]]:
        s = square.region_constrained_sampler(region=region)
        np.testing.assert_allclose(s.target, expected, atol=1e-10)
        assert s.delta == pytest.approx(0, abs=1e-10)
        assert np.max((s.target - region) @ s.beta) <= 1e-10


def test_concave_polygon(square):
    region = [(-2, -2), (2, -2), (2, 2), (1, 2), (1, -1), (-1, -1), (-1, 2), (-2, 2)]
    constrained = square.region_constrained_sampler(region=region)
    np.testing.assert_array_equal(constrained.target, [0, 0])
    spanning = square.region_spanning_sampler(region=region, targets=[[0, -1]])
    for sampler in (constrained, spanning):
        np.testing.assert_array_equal(sampler.region, region)
        assert not sampler.contains(constrained.target)
        assert sampler.contains(region).all()
        assert sampler.contains([1, 0])
        samples = sampler.sample(100, seed=0)
        assert sampler.contains(samples.phi).all()
        assert sampler.last_efficiency == sampler.last_accepted / sampler.last_proposed


@pytest.mark.parametrize("manual", [False, True])
@pytest.mark.parametrize("k", [1, 2])
def test_enumerated_probabilities(square, manual, k):
    if k == 2:
        ls = square
        region = [(0.5, -2), (2, -2), (2, 2), (0.5, 2)]
        target = [1, -0.5] if manual else None
    else:
        ls = Landscape(theta=np.tile([-1., 1.], (4, 1)), alphabet=["A", "B"])
        region = (0.5, 4.)
        target = 1.5 if manual else None
    s = ls.region_constrained_sampler(region=region, target=target)
    if manual:
        assert s.delta > 0
    idx = np.array(list(product(range(2), repeat=4)))
    phi = ls.evaluate(seqs=["".join(s) for s in product("AB", repeat=4)])
    proposal = s._engine._probs[0][np.arange(4), idx].prod(1)
    inside = s.contains(phi)
    acceptance = s._accept_prob(phi[inside])
    assert (acceptance <= 1).all()
    joint = proposal[inside] * acceptance
    assert len(joint) > 1 and joint.min() > 0
    np.testing.assert_allclose(joint, joint[0], rtol=1e-13)


def test_outside(square):
    with pytest.raises(ValueError):
        square.optimal_target([(3, -1), (4, 0), (3, 1)])


@pytest.mark.parametrize("target", [[2, 0], [2, 2], [3, 1], [np.nan, 1], [0]])
def test_invalid_manual_target(square, target):
    with pytest.raises(ValueError):
        square.region_constrained_sampler(region=[(1, 0), (0, 1), (0, 0)], target=target)


def test_nonconverged_interval_tilt():
    ls = Landscape(theta=np.tile([-1., 1.], (4, 1)), alphabet=["A", "B"], max_iter=1)
    with pytest.raises(ValueError, match="converge"):
        ls.region_constrained_sampler(region=(2., 4.))


def test_three_traits():
    ls = Landscape(thetas=np.random.default_rng(0).normal(size=(3, 6, 4)), alphabet="dna")
    ls.mean_constrained_sampler(target=ls.mean())
    with pytest.raises(ValueError, match="K=2"):
        ls.region_constrained_sampler(region=np.eye(3))
    with pytest.raises(ValueError, match="K=2"):
        ls.region_spanning_sampler(targets=[ls.mean()])
