"""E3: coplanar family (copycost.coplanar)."""
import numpy as np
import pytest

from copycost import coplanar as cp_

LS = [2, 3, 4, 6, 8]


@pytest.mark.parametrize("L", LS)
def test_joint_povm_marginals_and_closed_form(L):
    eta = cp_.eta_joint(L)
    assert eta == pytest.approx(cp_.eta_closed_form(L), abs=1e-12)
    E, lab = cp_.axis_povm(cp_.joint_axes(L))
    tab = cp_.joint_table(L)
    I = np.eye(2)
    assert np.allclose(sum(E), I)
    assert all(np.linalg.eigvalsh(e).min() > -1e-12 for e in E)
    for l, A in enumerate(cp_.observables(L)):
        marg = sum(e for e, b in zip(E, tab[:, l]) if b == 1)
        assert np.allclose(marg, (I + eta * A) / 2, atol=1e-12)


def test_trine_sharpness():
    assert cp_.eta_joint(3) == pytest.approx(2 / 3)
    assert cp_.second_moments(3)["joint"] == pytest.approx(9 / 4)


@pytest.mark.parametrize("L", [2, 3, 4])
def test_joint_construction_attains_sdp_threshold(L):
    pytest.importorskip("cvxpy")
    assert cp_.eta_sdp(L) == pytest.approx(cp_.eta_joint(L), abs=1e-6)


@pytest.mark.parametrize("M", [2, 3, 12, 24])
def test_random_direction_estimator_unbiased(M):
    """E[2 o (u.n)] = r.n and E[(2 o (u.n))^2] = 2 exactly, as operator identities."""
    from copycost.estimation_cost import is_unbiased, second_moment
    E, lab = cp_.axis_povm(cp_.random_axes(M))
    tab = cp_.random_table(5, M)
    for l, A in enumerate(cp_.observables(5)):
        assert is_unbiased(E, tab[:, l], A)
        assert second_moment(E, tab[:, l]) == pytest.approx(2.0, abs=1e-12)
        assert second_moment(E, tab[:, l], rho=np.diag([0.9, 0.1])) == pytest.approx(2.0, abs=1e-12)


@pytest.mark.parametrize("L", [3, 6])
@pytest.mark.parametrize("learner", ["grouping", "joint", "random"])
def test_second_moments_monte_carlo(L, learner):
    rng = np.random.default_rng(L)
    r = np.array([0.3, -0.4])
    n = 300_000
    sm = cp_.second_moment_mc(L, learner, r, rng, n=n)
    expect = cp_.second_moments(L)[learner]
    # the second moments of these statistics do not depend on the state
    assert np.allclose(sm, expect, rtol=0, atol=5 * L ** 1.5 / np.sqrt(n))   # >= 5 s.e. for all three


def test_estimates_unbiased_on_instances():
    rng = np.random.default_rng(5)
    R = cp_.instances(rng, 3, m=4)
    mu = R @ cp_.directions(4).T
    for learner in cp_.LEARNERS:
        est = cp_.estimates(R, 2000, 4, learner, 400, rng)
        se = np.sqrt(cp_.second_moments(4)[learner] / (2000 * 400))
        assert np.abs(est.mean(0) - mu).max() < 6 * se


def test_instances_in_disc():
    R = cp_.instances(np.random.default_rng(0), 500, m=10)
    assert R.shape == (500, 10, 2)
    assert np.linalg.norm(R, axis=-1).max() <= cp_.RADIUS + 1e-12


def test_mean_excess_decreases_with_budget():
    rng = np.random.default_rng(3)
    R = cp_.instances(rng, 40, m=10)
    for learner in cp_.LEARNERS:
        a, _ = cp_.mean_excess(R, 50, 4, learner, 20, rng)
        b, _ = cp_.mean_excess(R, 2000, 4, learner, 20, rng)
        assert b < a
