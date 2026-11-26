"""Single source of truth for the v1 numerics: package drivers reproduce reference/ exactly,
and every SDP goes through one solver policy."""
import json

import numpy as np
import pytest

from copycost import reproduce as rp
from copycost.operators import Z


def test_sdp_eta_identical_to_reference():
    pytest.importorskip("cvxpy")
    assert rp.compare(rp.sdp_eta(), rp.load_reference("sdp_eta")) == []


def test_sim_pairs_identical_to_reference_first_angles():
    """The first angles of Fig. 4 (same generator order as the v1 script)."""
    ref = rp.load_reference("sim_pairs")
    out = rp.sim_pairs(thetas=ref["theta_deg"][:2])
    for k in ("oracle", "grouped", "joint"):
        assert out[k] == ref[k][:2]


def test_born_rule_model_is_selection_model():
    """checks.binomial_model_success delegates to selection.success_nonadaptive (same draws)."""
    from copycost import checks, selection
    for L in ("grouped", "joint"):
        a = checks.binomial_model_success(300, 10, 0.1, L, 500, np.random.default_rng(4))
        b = selection.success_nonadaptive(300, 3, L, np.random.default_rng(4), T=500, K=30, eps=0.1)
        assert a == b


def test_sdp_solver_policy_raises_on_failure(monkeypatch):
    """If neither Clarabel nor SCS reports an optimal solution, the SDP must raise, not return a number."""
    pytest.importorskip("cvxpy")
    import cvxpy as cp
    from copycost.sdp import eta_star, solve_joint_sharpness

    def failing_solve(self, *a, **k):
        self._status = cp.SOLVER_ERROR
    monkeypatch.setattr(cp.Problem, "solve", failing_solve)
    with pytest.raises(RuntimeError):
        eta_star([Z])
    monkeypatch.undo()
    eta, F = solve_joint_sharpness([Z, Z], return_povm=True)
    assert eta == pytest.approx(1, abs=1e-6)
    assert np.allclose(sum(F.values()), np.eye(2), atol=1e-6)


def test_sdp_input_validation():
    from copycost.sdp import solve_joint_sharpness
    with pytest.raises(ValueError):
        solve_joint_sharpness([])
    with pytest.raises(ValueError):
        solve_joint_sharpness([0 * Z])
    with pytest.raises(ValueError):
        solve_joint_sharpness([np.array([[0, 1], [0, 0]], complex)])
    with pytest.raises(ValueError):
        solve_joint_sharpness([Z, np.eye(4)])


def test_one_sdp_implementation():
    """kappa.eta_star_group and jointpovm.sdp.eta_star use copycost.sdp.solve_joint_sharpness."""
    pytest.importorskip("cvxpy")
    from copycost import kappa as kp
    from jointpovm.sdp import eta_star as eta_jp
    A = [kp.pauli(s) for s in "XYZ"]
    assert kp.eta_star_group(A, (0, 1, 2)) == pytest.approx(1 / np.sqrt(3), abs=1e-6)
    assert eta_jp(A) == pytest.approx(1 / np.sqrt(3), abs=1e-8)


def test_compare_helper():
    assert rp.compare({"a": [1.0, 2.0]}, {"a": [1.0, 2.0]}) == []
    assert rp.compare({"a": [1.0, 2.5]}, {"a": [1.0, 2.0]}) != []
    assert json.loads(json.dumps(rp.compare({}, {"b": 1})))
