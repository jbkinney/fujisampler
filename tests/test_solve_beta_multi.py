"""Tests for the shared tilt solver.

The solver minimizes the convex objective f(beta) = Phi(beta) - beta . phi over
beta. These tests pin the two properties that follow from convexity: f decreases
at every accepted step, and a target outside the achievable region is rejected
promptly rather than by exhausting the iteration budget.
"""

import numpy as np
import pytest

import fujisampler._multitrait as M
from fujisampler import Landscape


def test_single_trait_requires_backtracking():
    """An undamped first step overshoots the solution and saturates the tilt."""
    theta = np.zeros((1, 20))
    theta[0, -1] = 1.0
    landscape = Landscape(theta=theta, alphabet="protein")
    # The tilted mean is exp(beta) / (19 + exp(beta)).
    expected = np.log(171.0)
    assert landscape.beta(0.9) == pytest.approx(expected, abs=1e-9)
    sampler = landscape.mean_constrained_sampler(target=0.9)
    assert sampler.beta == pytest.approx(expected, abs=1e-9)


def test_single_trait_respects_mask_and_iteration_limit():
    theta = np.array([[0.0, 1.0, np.nan, np.nan]])
    landscape = Landscape(theta=theta, alphabet="dna")
    assert landscape.beta(0.75) == pytest.approx(np.log(3.0), abs=1e-9)
    limited = Landscape(theta=theta, alphabet="dna", max_iter=1)
    with pytest.raises(ValueError, match="did not converge"):
        limited.beta(0.75)


@pytest.fixture
def dense():
    rng = np.random.default_rng(3)
    return [rng.standard_normal((20, 4)) * 0.4 for _ in range(2)]


@pytest.fixture
def masked():
    """The same shape with 40% of levels excluded, as a NaN in theta."""
    rng = np.random.default_rng(3)
    thetas = [rng.standard_normal((20, 4)) * 0.4 for _ in range(2)]
    hole = rng.random((20, 4)) < 0.4
    hole[:, 0] = False                       # every factor keeps a level
    for t in thetas:
        t[hole] = np.nan
    return thetas


def _padded(thetas):
    ls = Landscape(thetas=thetas, alphabet="dna")
    return ls, ls._thetas, ls._logw


def _count_gradient_calls(thetas, phi, logw, monkeypatch):
    calls = []
    original = M.expected_phi

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(M, "expected_phi", counted)
    try:
        M.solve_beta_multi(thetas, phi, logw=logw)
    except ValueError:
        pass
    return len(calls)


def _far_outside(ls):
    verts = ls.boundary()
    lo, hi = verts.min(axis=0), verts.max(axis=0)
    return lo + (hi - lo) * 2.0


@pytest.mark.parametrize("which", ["dense", "masked"])
def test_solves_achievable_targets(which, dense, masked, request):
    ls, thetas, logw = _padded(request.getfixturevalue(which))
    rng = np.random.default_rng(0)
    verts = ls.boundary()
    lo, hi = verts.min(axis=0), verts.max(axis=0)
    n = 0
    while n < 25:
        phi = rng.uniform(lo, hi)
        if not ls.contains(phi):
            continue
        beta = M.solve_beta_multi(thetas, phi, logw=logw)
        assert np.max(np.abs(M.expected_phi(thetas, beta, logw) - phi)) < 1e-10
        n += 1


@pytest.mark.parametrize("which", ["dense", "masked"])
def test_rejects_unachievable_targets(which, dense, masked, request):
    ls, thetas, logw = _padded(request.getfixturevalue(which))
    with pytest.raises(ValueError, match="no tilt reproduces phi_target"):
        M.solve_beta_multi(thetas, _far_outside(ls), logw=logw)


def test_objective_decreases_monotonically(dense):
    """Convexity is used: every accepted step lowers f(beta) = Phi - beta.phi."""
    ls, thetas, logw = _padded(dense)
    rng = np.random.default_rng(1)
    verts = ls.boundary()
    lo, hi = verts.min(axis=0), verts.max(axis=0)
    phi = next(p for p in (rng.uniform(lo, hi) for _ in range(200))
               if ls.contains(p))

    seen = []
    original = M.log_partition_multi

    def record(th, b, lw=None):
        value = original(th, b, lw)
        seen.append(value - float(np.dot(b, phi)))
        return value

    M.log_partition_multi = record
    try:
        M.solve_beta_multi(thetas, phi, logw=logw)
    finally:
        M.log_partition_multi = original

    accepted = np.array(seen)
    assert len(accepted) >= 2
    assert accepted.min() == accepted[-1] or np.all(np.diff(accepted) <= 1e-12)


@pytest.mark.parametrize("which", ["dense", "masked"])
def test_unachievable_target_is_cheap(which, dense, masked, request, monkeypatch):
    """Rejection must not cost an order of magnitude more than a solve.

    Before the solver minimized f directly, an unachievable target on a masked
    landscape ran the line search to its limit on every Newton step and needed
    about 167 gradient evaluations, against 7 on the dense equivalent. Padding
    introduced by masking must not reopen that gap.
    """
    ls, thetas, logw = _padded(request.getfixturevalue(which))
    n = _count_gradient_calls(thetas, _far_outside(ls), logw, monkeypatch)
    assert n <= 25


def test_masked_and_dense_rejection_cost_match(dense, masked, monkeypatch):
    ls_d, th_d, lw_d = _padded(dense)
    ls_m, th_m, lw_m = _padded(masked)
    n_d = _count_gradient_calls(th_d, _far_outside(ls_d), lw_d, monkeypatch)
    n_m = _count_gradient_calls(th_m, _far_outside(ls_m), lw_m, monkeypatch)
    assert n_m <= 3 * n_d


def test_density_is_minus_inf_outside(masked):
    ls, _, _ = _padded(masked)
    with np.errstate(invalid="ignore", over="ignore"):
        assert ls.log_density(_far_outside(ls)) == -np.inf
