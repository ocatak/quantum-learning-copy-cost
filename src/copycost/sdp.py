"""Joint-measurability threshold by semidefinite programming.

eta*(A_1..A_G) = max eta  s.t. there is a POVM {F_b}_{b in {+-1}^G} with marginals (I + eta b_k A_k)/2.
For a single group, 1/eta*^2 is its cost in the covering program of Definition 3; the incompatibility
number kappa of a family is the value of that program over all groups (see ``copycost.kappa``).

``solve_joint_sharpness`` is the only implementation of this program in the repository;
``copycost.kappa.eta_star_group`` and ``jointpovm.sdp.eta_star`` call it.

Solver policy (all callers): Clarabel first; if it does not report an optimal solution, SCS at
eps = 1e-9; if that is not optimal either, ``RuntimeError``. "Solution may be inaccurate" warnings
are suppressed because an inaccurate solve is caught by the status check.
"""
from __future__ import annotations

import itertools
import warnings

import numpy as np

from .operators import X, Z


def check_binary_observables(A, tol: float = 1e-8) -> list[np.ndarray]:
    """Validate a family of binary observables: a nonempty list of square matrices of equal shape,
    each Hermitian with A^2 = I. Returns the list as numpy arrays; raises ValueError otherwise."""
    A = [np.asarray(a) for a in A]
    if len(A) == 0:
        raise ValueError("need at least one observable")
    d = A[0].shape
    for k, a in enumerate(A):
        if a.ndim != 2 or a.shape[0] != a.shape[1] or a.shape != d:
            raise ValueError(f"observable {k} has shape {a.shape}; all must be square of shape {d}")
        if np.abs(a - a.conj().T).max() > tol:
            raise ValueError(f"observable {k} is not Hermitian")
        if np.abs(a @ a - np.eye(d[0])).max() > tol:
            raise ValueError(f"observable {k} does not satisfy A^2 = I (not a +-1-valued observable)")
    return A


def solve_joint_sharpness(A: list[np.ndarray], clarabel_opts: dict | None = None,
                          return_povm: bool = False):
    """Solve the joint-measurability SDP for the observables A (each Hermitian with A_k^2 = I;
    checked, ValueError otherwise).

    clarabel_opts: extra keyword arguments for Clarabel (e.g. tolerances); None = solver defaults.
    Returns eta*, or (eta*, {b: F_b}) with numpy effects if return_povm is True.
    """
    import cvxpy as cp
    A = check_binary_observables(A)
    d, G = A[0].shape[0], len(A)
    eta = cp.Variable()
    outs = list(itertools.product([1, -1], repeat=G))
    F = {b: cp.Variable((d, d), hermitian=True) for b in outs}
    cons = [F[b] >> 0 for b in outs] + [sum(F.values()) == np.eye(d)]
    for k in range(G):
        cons.append(sum(F[b] for b in outs if b[k] == 1) == (np.eye(d) + eta * A[k]) / 2)
    prob = cp.Problem(cp.Maximize(eta), cons)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Solution may be inaccurate")
        prob.solve(solver=cp.CLARABEL, **(clarabel_opts or {}))
        if prob.status != cp.OPTIMAL:
            prob.solve(solver=cp.SCS, eps=1e-9, max_iters=200000)
    if prob.status != cp.OPTIMAL:
        raise RuntimeError(f"joint-measurability SDP ended with status {prob.status}")
    if return_povm:
        return float(eta.value), {b: np.asarray(F[b].value) for b in outs}
    return float(eta.value)


def eta_star(A: list[np.ndarray]) -> float:
    """eta*(A) with Clarabel's default tolerances (the setting of Table 3 of the paper, v2)."""
    return solve_joint_sharpness(A)


def pair_observables(theta_deg: float) -> list[np.ndarray]:
    """Z and cos(theta) Z + sin(theta) X: two qubit observables at angle theta on the Bloch sphere."""
    t = np.radians(theta_deg)
    return [Z, np.cos(t) * Z + np.sin(t) * X]


def pair_threshold(theta_deg):
    """Closed form of Proposition 4: 1/(cos(theta/2) + sin(theta/2))."""
    t = np.radians(theta_deg)
    return 1 / (np.cos(t / 2) + np.sin(t / 2))
