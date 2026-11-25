"""Convex program for the estimation cost of a fixed POVM (copycost.estimation_cost)."""
import numpy as np
import pytest

pytest.importorskip("cvxpy")

from copycost import coplanar as cp_
from copycost import estimation_cost as ec
from copycost.operators import X, Z


def test_random_direction_povm_costs_two():
    """Random direction (12 axes) for the L = 3 coplanar family: cost 2, attained by 2 o (u.n)."""
    E, _ = cp_.axis_povm(cp_.random_axes(12))
    res = ec.estimation_cost(E, cp_.observables(3))
    assert res["cost"] == pytest.approx(2.0, abs=1e-6)
    assert np.allclose(res["per_observable"], 2.0, atol=1e-6)


def test_trine_joint_povm_binary_costs_nine_quarters():
    """Trine joint POVM (sharpness 2/3) with binary post-processing b_l/eta: cost 9/4."""
    E, _ = cp_.axis_povm(cp_.joint_axes(3))
    tab = cp_.joint_table(3)
    res = ec.estimation_cost(E, cp_.observables(3), labels=[list(tab[:, l]) for l in range(3)])
    assert res["cost"] == pytest.approx(9 / 4, abs=1e-6)


def test_trine_joint_povm_unrestricted_costs_two():
    """The same POVM with unrestricted (linear) post-processing reaches 2: the 9/4 is a property of
    binary-outcome estimators, not of the measurement."""
    E, _ = cp_.axis_povm(cp_.joint_axes(3))
    val, f = ec.min_second_moment(E, cp_.observables(3)[1], return_estimator=True)
    assert val == pytest.approx(2.0, abs=1e-6)
    assert ec.is_unbiased(E, f, cp_.observables(3)[1], tol=1e-6)
    assert ec.second_moment(E, f) == pytest.approx(val, abs=1e-6)


def test_grouping_costs():
    """Grouping over L contexts: L if each candidate uses only its own context, 2 with linear inversion."""
    L = 4
    E, lab = cp_.grouping_povm(L)
    own = [[o if i == l else 0 for i, o in lab] for l in range(L)]
    assert ec.estimation_cost(E, cp_.observables(L), labels=own)["cost"] == pytest.approx(L, abs=1e-6)
    assert ec.estimation_cost(E, cp_.observables(L))["cost"] == pytest.approx(2, abs=1e-6)


def test_sharp_measurement_costs_one_and_infeasible_is_inf():
    P = [(np.eye(2) + Z) / 2, (np.eye(2) - Z) / 2]
    assert ec.min_second_moment(P, Z) == pytest.approx(1.0, abs=1e-6)
    assert ec.min_second_moment(P, X) == np.inf          # X is not in the span of the Z projectors


def test_coarse_grain():
    E, _ = cp_.axis_povm(cp_.joint_axes(3))
    cg = ec.coarse_grain(E, [0] * len(E))
    assert len(cg) == 1 and np.allclose(cg[0], np.eye(2))
