"""Independent property / edge tests of the copycost public API (README + docstrings only).

Written by an independent tester from the paper and the public API only, with independent reference
code in ``tests/indep_ref.py``. Added to the suite in the v2 fix round.
"""
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import indep_ref as ref  # noqa: E402  (independent reference code)

from copycost import contrasts, coplanar, estimation_cost, kappa, operators, sdp, selection, tilted  # noqa: E402

warnings.filterwarnings("ignore")
Zm = np.diag([1.0, -1.0]).astype(complex)
Xm = np.array([[0, 1], [1, 0]], dtype=complex)


# ------------------------------------------------------------------ joint sharpness / SDP
@pytest.mark.parametrize("theta", [0.0, 180.0])
def test_pair_threshold_endpoints(theta):
    # theta = 0 and pi: A' = +-A, compatible, eta* = 1
    assert sdp.pair_threshold(theta) == pytest.approx(1.0, abs=1e-12)
    assert sdp.eta_star(sdp.pair_observables(theta)) == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("theta", [1.0, 37.0, 90.0, 135.0, 179.0])
def test_pair_threshold_matches_own_sdp(theta):
    own = ref.eta_sdp([m for m in sdp.pair_observables(theta)])
    assert sdp.pair_threshold(theta) == pytest.approx(own, abs=1e-6)
    assert sdp.eta_star(sdp.pair_observables(theta)) == pytest.approx(own, abs=1e-6)


def test_single_and_commuting_groups_have_eta_one():
    assert sdp.solve_joint_sharpness([Zm]) == pytest.approx(1.0, abs=1e-6)
    ZI, IZ = np.kron(Zm, np.eye(2)), np.kron(np.eye(2), Zm)
    assert sdp.solve_joint_sharpness([ZI, IZ, ZI @ IZ]) == pytest.approx(1.0, abs=1e-6)


def test_solve_joint_sharpness_return_povm_is_valid():
    A = operators.anticommuting_set(1)  # X, Y, Z (some order)
    eta, F = sdp.solve_joint_sharpness(A, return_povm=True)
    assert eta == pytest.approx(1 / math.sqrt(3), abs=1e-6)
    tot = sum(F.values())
    assert np.allclose(tot, np.eye(2), atol=1e-6)
    assert min(np.linalg.eigvalsh(Fb).min() for Fb in F.values()) > -1e-6


def test_solve_joint_sharpness_rejects_non_involution():
    """Docstring requires A_k^2 = I. A non-binary input (0.5 Z) should be rejected, not solved."""
    with pytest.raises((ValueError, AssertionError)):
        sdp.solve_joint_sharpness([0.5 * Zm, Xm])


def test_solve_joint_sharpness_rejects_non_hermitian():
    N = np.array([[0, 1], [0, 0]], dtype=complex)
    with pytest.raises((ValueError, AssertionError)):
        sdp.solve_joint_sharpness([N, Zm])


def test_solve_joint_sharpness_rejects_shape_mismatch():
    with pytest.raises(Exception):
        sdp.solve_joint_sharpness([Zm, np.kron(Zm, Zm)])


# ------------------------------------------------------------------ operators
@pytest.mark.parametrize("q", [1, 2, 3])
def test_anticommuting_set(q):
    A = operators.anticommuting_set(q)
    assert len(A) == 2 * q + 1
    for i, a in enumerate(A):
        assert np.allclose(a @ a, np.eye(2**q))
        for b in A[i + 1:]:
            assert np.allclose(a @ b + b @ a, 0)
    F = operators.joint_povm(A[:3])
    assert np.allclose(sum(F.values()), np.eye(2**q))
    assert min(np.linalg.eigvalsh(f).min() for f in F.values()) > -1e-12


# ------------------------------------------------------------------ kappa LP
def test_kappa_lp_trivial_and_pair():
    k, cover = kappa.kappa_lp(2, {(0,): 1.0, (1,): 1.0})
    assert k == pytest.approx(2.0)
    e = sdp.pair_threshold(20.0)
    k, cover = kappa.kappa_lp(2, {(0,): 1.0, (1,): 1.0, (0, 1): e})
    assert k == pytest.approx(1 + math.sin(math.radians(20)), abs=1e-7)


def test_kappa_lp_uncovered_candidate_is_an_error():
    """Candidate 1 belongs to no group: the covering LP is infeasible; this must not return a number."""
    with pytest.raises(Exception):
        out = kappa.kappa_lp(2, {(0,): 1.0})
        if not np.isfinite(out[0]):
            raise ValueError("infeasible")


def test_kappa_thresholds_match_own_five_cycle():
    labels = ["IX", "XI", "IY", "ZY", "YX"]
    A = [kappa.pauli(l) for l in labels]
    eta = kappa.thresholds(A)
    own = ref.all_thresholds([ref.pauli(l) for l in labels])
    for C, v in own.items():
        key = C if C in eta else tuple(C)
        assert eta[key] == pytest.approx(v, abs=1e-5)
    k, _ = kappa.kappa_lp(5, eta)
    assert k == pytest.approx(2.5, abs=1e-6)


def test_pauli_bad_label():
    with pytest.raises(Exception):
        kappa.pauli("XQ")


def test_Lambda_single_block_is_one():
    A = operators.anticommuting_set(2)
    assert kappa.Lambda(A, np.random.default_rng(0), starts=20, iters=100) == pytest.approx(1.0, abs=1e-6)


# ------------------------------------------------------------------ E1 contrasts
@pytest.mark.parametrize("theta", [5.0, 20.0, 60.0, 90.0, 150.0])
def test_per_copy_variance_matches_own(theta):
    own = ref.e1_variances(math.radians(theta))
    for lr in ["ideal", "grouped", "joint", "contrast"]:
        assert contrasts.per_copy_variance(theta, lr) == pytest.approx(own[lr][0], abs=1e-12)


@pytest.mark.parametrize("theta", [20.0, 60.0])
def test_per_copy_variance_on_instance(theta):
    own = ref.e1_variances(math.radians(theta), g=0.02)
    for lr in ["ideal", "joint", "contrast"]:
        assert contrasts.per_copy_variance(theta, lr, g=0.02) == pytest.approx(own[lr][0], abs=1e-12)


def test_per_copy_variance_theta_zero():
    # theta = 0: A = A', contrast is the zero operator, joint POVM reports j = k
    assert contrasts.per_copy_variance(0.0, "contrast") == pytest.approx(0.0, abs=1e-15)
    assert contrasts.per_copy_variance(0.0, "joint") == pytest.approx(0.0, abs=1e-15)
    assert contrasts.per_copy_variance(0.0, "ideal") == pytest.approx(2.0)


def test_per_copy_variance_theta_pi():
    # theta = pi: s = 1, c = 0 -> joint 4 s (c + s) = 4, contrast 4 s^2 = 4
    assert contrasts.per_copy_variance(180.0, "joint") == pytest.approx(4.0, abs=1e-12)
    assert contrasts.per_copy_variance(180.0, "contrast") == pytest.approx(4.0, abs=1e-12)


def test_instance_r_theta_zero_raises():
    with pytest.raises((ValueError, ZeroDivisionError)):
        contrasts.instance_r(0.0, 0.02)


def test_instance_r_too_large_raises():
    with pytest.raises(ValueError):
        contrasts.instance_r(1.0, 0.5)  # r = 0.5/(2 sin 0.5deg) >> 1


def test_instance_r_value():
    assert contrasts.instance_r(180.0, 0.02) == pytest.approx(0.01)
    assert contrasts.instance_r(20.0, 0.02) == pytest.approx(0.02 / (2 * math.sin(math.radians(10))))


def test_bad_learner_name():
    with pytest.raises((ValueError, KeyError)):
        contrasts.per_copy_variance(20.0, "nonsense")
    with pytest.raises((ValueError, KeyError)):
        contrasts.p_correct_exact(100, 20.0, "nonsense", 0.02)


@pytest.mark.parametrize("lr", ["ideal", "joint", "contrast"])
def test_p_correct_exact_matches_own(lr):
    for B in [1, 2, 3, 50, 501]:
        assert contrasts.p_correct_exact(B, 20.0, lr, 0.02) == pytest.approx(
            ref.e1_success(B, math.radians(20), lr), abs=1e-10)


def test_p_correct_exact_grouped_matches_own_even_B():
    for B in [2, 50, 500]:
        assert contrasts.p_correct_exact(B, 20.0, "grouped", 0.02) == pytest.approx(
            ref.e1_success(B, math.radians(20), "grouped"), abs=1e-10)


def test_p_correct_exact_budget_zero():
    """B = 0: no data, the fair coin gives 1/2 (or the function rejects B < 1)."""
    try:
        p = contrasts.p_correct_exact(0, 20.0, "contrast", 0.02)
    except ValueError:
        return
    assert p == pytest.approx(0.5)


@pytest.mark.parametrize("lr", ["ideal", "joint", "contrast"])
def test_b90_exact_is_minimal(lr):
    b = contrasts.b90_exact(20.0, lr, 0.02)
    assert contrasts.p_correct_exact(b, 20.0, lr, 0.02) >= 0.9
    assert contrasts.p_correct_exact(b - 1, 20.0, lr, 0.02) < 0.9


def test_p_correct_mc_deterministic():
    a = contrasts.p_correct_mc(300, 20.0, "joint", 0.02, np.random.default_rng(5), T=2000)
    b = contrasts.p_correct_mc(300, 20.0, "joint", 0.02, np.random.default_rng(5), T=2000)
    assert a == b


def test_joint_probs_normalised_and_marginals():
    for th in [0.0, 20.0, 90.0, 180.0]:
        p = contrasts.joint_probs(th, 0.0)
        assert np.all(p >= -1e-15) and p.sum() == pytest.approx(1.0)


# ------------------------------------------------------------------ E2 tilted family
@pytest.mark.parametrize("K", [2, 3, 4, 7])
def test_tilted_candidates_are_binary_and_pairwise_incompatible(K):
    A = tilted.candidates(K)
    d = A[0].shape[0]
    for i, a in enumerate(A):
        assert np.allclose(a @ a, np.eye(d))
        for b in A[i + 1:]:
            assert not np.allclose(a @ b, b @ a)


@pytest.mark.parametrize("K", [2, 4, 9, 20])
def test_kappa_cover_params_formula(K):
    eps = 1 / K
    eta, p = tilted.kappa_cover_params(K)
    assert eta == pytest.approx(1 / (math.cos(eps) + math.sqrt(K) * math.sin(eps)), rel=1e-12)
    assert p == pytest.approx(eta * math.cos(eps), rel=1e-12)


@pytest.mark.parametrize("eps", [1e-3, 1e-9, 0.0])
def test_kappa_cover_params_eps_to_zero(eps):
    eta, p = tilted.kappa_cover_params(5, eps)
    assert np.isfinite(eta) and np.isfinite(p)
    assert eta == pytest.approx(1.0, abs=5 * math.sqrt(5) * max(eps, 1e-12))
    assert 0.0 <= p <= 1.0


def test_kappa_cover_povm_matches_own():
    F = tilted.kappa_cover_povm(4)
    G, eta, p = ref.tilted_cover_effects(4, 0.25)
    A = tilted.candidates(4)
    d = A[0].shape[0]
    for k in range(4):
        mk = sum(f for b, f in F.items() if b[k] == 1)
        assert np.allclose(mk, (np.eye(d) + eta * A[k]) / 2, atol=1e-12)
    assert min(np.linalg.eigvalsh(f).min() for f in F.values()) > -1e-12


def test_lower_bound_t_requires_B_ge_K_over_4():
    assert tilted.lower_bound_t(8, 8) == pytest.approx(0.25)
    with pytest.raises(ValueError):
        tilted.lower_bound_t(1, 16)  # B < K/4 -> t = 1 > 1/2, outside the theorem


def test_lower_bound_excess_values():
    K, B = 8, 1000
    eps = 1 / K
    assert tilted.lower_bound_excess(B, K) == pytest.approx(math.sin(eps) / 8 * math.sqrt(K / B))
    assert tilted.lower_bound_excess(B, K, expected=True) == pytest.approx(math.sin(eps) / 16 * math.sqrt(K / B))


@pytest.mark.parametrize("K", [2, 4, 6])
def test_kl_sum_bound_on_random_povms(K):
    rng = np.random.default_rng(K)
    Z0, P = tilted.operators(K)
    d = P[0].shape[0]
    for _ in range(10):
        E = tilted.random_povm(d, int(rng.integers(2, 2 * d + 2)), rng)
        assert np.allclose(sum(E), np.eye(d), atol=1e-10)
        for t in [0.1, 0.3, 0.5]:
            v = tilted.kl_sum(E, P, t)
            assert v == pytest.approx(ref.kl_sum(E, P, t), abs=1e-12)
            assert v <= t**2 / (1 - t) + 1e-12


@pytest.mark.parametrize("lr", ["contrast", "grouped", "joint"])
def test_tilted_success_deterministic(lr):
    a = tilted.correct(200, 4, lr, np.random.default_rng(11), T=500)
    b = tilted.correct(200, 4, lr, np.random.default_rng(11), T=500)
    assert np.array_equal(a, b)


@pytest.mark.parametrize("lr", ["contrast", "grouped", "joint"])
def test_tilted_success_small_budget(lr):
    # B smaller than K (and B = 0): no information, random tie-breaking gives about 1/K
    K = 8
    for B in [0, 3]:
        try:
            p = tilted.success(B, K, lr, np.random.default_rng(3), T=4000)
        except ValueError:
            continue
        if B == 0:
            assert p == pytest.approx(1 / K, abs=0.03)
        assert 0.0 <= p <= 1.0


@pytest.mark.parametrize("lr", ["contrast", "grouped", "joint"])
def test_tilted_success_matches_own(lr):
    B = {"contrast": 262, "joint": 787, "grouped": 4349}[lr]
    p_pkg = tilted.success(B, 4, lr, np.random.default_rng(21), T=20000)
    p_own = ref.tilted_success_counts(B, 4, lr, np.random.default_rng(22), 20000)
    assert abs(p_pkg - p_own) < 4 * math.sqrt(2 * 0.09 / 20000)


def test_tilted_eps_zero_grouped_is_chance():
    # eps = 0: all candidates equal Z_0, nothing to learn
    p = tilted.success(400, 4, "grouped", np.random.default_rng(1), T=4000, eps=0.0)
    assert p == pytest.approx(0.25, abs=0.03)


def test_tilted_bad_learner():
    with pytest.raises((ValueError, KeyError)):
        tilted.success(100, 4, "nonsense", np.random.default_rng(0), T=10)


# ------------------------------------------------------------------ E3 coplanar
@pytest.mark.parametrize("L", [2, 3, 4, 5, 8, 12])
def test_coplanar_eta(L):
    cf = 1 / (L * math.sin(math.pi / (2 * L)))
    assert coplanar.eta_closed_form(L) == pytest.approx(cf, rel=1e-12)
    assert coplanar.eta_joint(L) == pytest.approx(cf, rel=1e-12)
    tab = coplanar.joint_table(L)
    assert set(np.unique(tab)) <= {-1, 1}


@pytest.mark.parametrize("L", [2, 3, 6])
def test_coplanar_second_moments(L):
    sm = coplanar.second_moments(L)
    vals = {k: (max(v) if np.ndim(v) else v) for k, v in sm.items()}
    assert vals["grouping"] == pytest.approx(L)
    assert vals["joint"] == pytest.approx(L**2 * math.sin(math.pi / (2 * L)) ** 2)
    assert vals["random"] == pytest.approx(2.0)


def test_coplanar_mean_excess_deterministic():
    R = coplanar.instances(np.random.default_rng(0), 5)
    a = coplanar.mean_excess(R, 300, 3, "joint", 10, np.random.default_rng(4))
    b = coplanar.mean_excess(R, 300, 3, "joint", 10, np.random.default_rng(4))
    assert a == b


def test_coplanar_mean_excess_matches_own():
    R = coplanar.instances(np.random.default_rng([20261127, 0]), 400)
    for lr in ["grouping", "random"]:
        m_pkg, se = coplanar.mean_excess(R, 2000, 3, lr, 30, np.random.default_rng(1))
        m_own, _ = ref.coplanar_mean_excess(R, 2000, 3, lr, np.random.default_rng(2), 30)
        assert abs(m_pkg - m_own) < 4 * se


# ------------------------------------------------------------------ estimation-cost program
def test_estimation_cost_sharp_measurement():
    E = [(np.eye(2) + Zm) / 2, (np.eye(2) - Zm) / 2]
    assert estimation_cost.min_second_moment(E, Zm) == pytest.approx(1.0, abs=1e-6)


def test_estimation_cost_matches_own_random_axes():
    eff, _ = ref.axis_povm_xz(np.arange(5) * np.pi / 5)
    for phi in [0.0, 0.3, 1.1]:
        A = math.cos(phi) * Zm + math.sin(phi) * Xm
        own = ref.min_second_moment(eff, A)[0]
        assert estimation_cost.min_second_moment(eff, A) == pytest.approx(own, abs=1e-6)


def test_estimation_cost_infeasible_is_flagged():
    """The trivial POVM {I} cannot estimate Z unbiasedly: the program is infeasible and must not
    return a finite cost silently."""
    E = [np.eye(2, dtype=complex)]
    try:
        v = estimation_cost.min_second_moment(E, Zm)
    except Exception:
        return
    assert not np.isfinite(v), f"returned finite cost {v} for an infeasible program"


# ------------------------------------------------------------------ H_{m,G} selection
def test_selection_deterministic_and_matches_own():
    a = selection.success_nonadaptive(4525, 3, "grouped", np.random.default_rng(8), T=20000)
    b = selection.success_nonadaptive(4525, 3, "grouped", np.random.default_rng(8), T=20000)
    assert a == b
    own = ref.hmg_success(4525, 3, "grouped", np.random.default_rng(9), 20000)
    assert abs(a - own) < 4 * math.sqrt(2 * 0.09 / 20000)


def test_selection_G_must_divide_K():
    with pytest.raises((ValueError, AssertionError)):
        selection.success_nonadaptive(1000, 4, "grouped", np.random.default_rng(0), T=10, K=90)


def test_selection_bad_learner():
    with pytest.raises((ValueError, KeyError)):
        selection.success_nonadaptive(1000, 3, "nonsense", np.random.default_rng(0), T=10)


# ------------------------------------------------------------------ added after probing
def test_solver_iteration_limit_never_returns_a_wrong_value():
    """Solver failure handling: with a crippled Clarabel the SDP must either raise or (after the documented
    SCS fallback) still return the right threshold."""
    A = sdp.pair_observables(20.0)
    try:
        v = sdp.solve_joint_sharpness(A, clarabel_opts=dict(max_iter=1))
    except Exception:
        return
    assert v == pytest.approx(sdp.pair_threshold(20.0), abs=1e-5)


def test_solve_joint_sharpness_empty_input():
    with pytest.raises(Exception):
        sdp.solve_joint_sharpness([])


@pytest.mark.parametrize("theta", [0.5, 1.0])
@pytest.mark.parametrize("lr", ["joint", "contrast"])
def test_per_copy_variance_unreachable_gap_raises(theta, lr):
    """At theta = 1 deg, g = 0.02 needs r = g/(2 sin(theta/2)) > 1: the instance does not exist
    (instance_r raises). per_copy_variance / b90_normal should raise too, not return a value
    (they return a negative variance for 'contrast')."""
    with pytest.raises(ValueError):
        contrasts.instance_r(theta, 0.02)
    with pytest.raises(ValueError):
        contrasts.per_copy_variance(theta, lr, 0.02)
    with pytest.raises(ValueError):
        contrasts.b90_normal(theta, lr, 0.02)


def test_lower_bound_t_zero_budget():
    with pytest.raises(ValueError):
        tilted.lower_bound_t(0, 4)
