"""Tests for the bundled example datasets."""

import numpy as np

from fujisampler import load_lac, load_gb1, gb1_p_bound, Landscape


def test_load_lac():
    landscape, wt = load_lac()
    assert isinstance(landscape, Landscape)
    assert landscape.K == 1
    assert len(wt) == 75
    phi_wt = landscape.evaluate(seq=wt)
    assert np.isfinite(phi_wt)
    assert landscape.phi_min < phi_wt < landscape.phi_max


def test_load_gb1():
    landscape, wt = load_gb1()
    assert isinstance(landscape, Landscape)
    assert landscape.K == 2
    assert len(wt) == 55
    phi_wt = landscape.evaluate(seq=wt)
    assert np.asarray(phi_wt).shape == (2,)
    # Model is gauged so wild type sits at (0, 0).
    assert np.allclose(phi_wt, [0.0, 0.0], atol=1e-9)


def test_gb1_p_bound():
    p = gb1_p_bound([-10.0, -10.0])
    assert 0.0 <= p <= 1.0
    ps = gb1_p_bound(np.array([[-10.0, -10.0], [50.0, 50.0]]))
    assert ps.shape == (2,)
    assert ps[0] > ps[1]
