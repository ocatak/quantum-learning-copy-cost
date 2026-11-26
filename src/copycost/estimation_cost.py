"""Worst-case second moment of the best unbiased estimators for a fixed POVM (convex program).

For a POVM {E_o} and observables A_1..A_K, an unbiased estimator of Tr(A_k rho) is a real function
f_k of the outcome with sum_o f_k(o) E_o = A_k. Its second moment on the state rho is
Tr(rho sum_o f_k(o)^2 E_o), so its worst case over states is lambda_max(sum_o f_k(o)^2 E_o). With a
label y = +-1 multiplying the estimate, the second moment is unchanged. The estimation cost of the POVM is

    cost = max_k  min_{f_k unbiased}  lambda_max( sum_o f_k(o)^2 E_o ),

(the minimisation separates over k). It is a semidefinite program: with E_o = V_o V_o^dag and
W = [f(1) V_1, ..., f(n) V_n], sum_o f(o)^2 E_o = W W^dag <= s I  iff  [[s I, W], [W^dag, I]] >= 0.

Restricted post-processing is a coarse-graining: if f_k may depend on the outcome only through a label
c_k(o) (for example the binary outcome b_k(o) reported for A_k by a joint measurement), the program is
solved on the coarse-grained POVM E'_c = sum_{o: c_k(o) = c} E_o (``coarse_grain``). For a joint POVM
with marginals (I + eta b A_k)/2 and binary labels, the only unbiased estimator is b/eta and the cost
is 1/eta^2.

Solver policy as in ``copycost.sdp``: Clarabel, then SCS, else RuntimeError; an infeasible program
(A_k not in the span of the effects) gives cost = inf.
"""
from __future__ import annotations

import warnings

import numpy as np


def _factor(E: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    """V with V V^dag = E (columns sqrt(lambda) v for the nonzero eigenpairs)."""
    w, U = np.linalg.eigh((E + E.conj().T) / 2)
    keep = w > tol
    return U[:, keep] * np.sqrt(w[keep])


def coarse_grain(effects: list[np.ndarray], labels) -> list[np.ndarray]:
    """Effects summed over outcomes with equal label (labels[o] is any hashable)."""
    out: dict = {}
    for E, c in zip(effects, labels):
        out[c] = out.get(c, 0) + E
    return list(out.values())


def min_second_moment(effects: list[np.ndarray], A: np.ndarray, return_estimator: bool = False):
    """min over unbiased f of lambda_max(sum_o f(o)^2 E_o) for one observable A.

    Returns numpy.inf (and estimator None) if no unbiased estimator exists, i.e. if A is not in the
    real span of the effects (for example the trivial POVM {I} and A = Z)."""
    import cvxpy as cp
    d = A.shape[0]
    V = [_factor(E) for E in effects]
    idx = [o for o, v in enumerate(V) if v.shape[1] > 0]
    n = len(effects)
    f = cp.Variable(n)
    s = cp.Variable()
    cons = [sum(f[o] * effects[o] for o in idx) == A]
    W = cp.hstack([f[o] * V[o] for o in idx])
    r = W.shape[1]
    M = cp.bmat([[s * np.eye(d), W], [W.H, np.eye(r)]])
    cons.append((M + M.H) / 2 >> 0)
    prob = cp.Problem(cp.Minimize(s), cons)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Solution may be inaccurate")
        prob.solve(solver=cp.CLARABEL)
        if prob.status in (cp.INFEASIBLE, cp.INFEASIBLE_INACCURATE):
            return (np.inf, None) if return_estimator else np.inf
        if prob.status != cp.OPTIMAL:
            prob.solve(solver=cp.SCS, eps=1e-9, max_iters=200000)
    if prob.status != cp.OPTIMAL:
        raise RuntimeError(f"estimation-cost SDP ended with status {prob.status}")
    val = float(s.value)
    if return_estimator:
        fv = np.zeros(n)
        fv[idx] = f.value[idx]
        return val, fv
    return val


def estimation_cost(effects: list[np.ndarray], observables: list[np.ndarray], labels=None) -> dict:
    """Estimation cost of a POVM for a family of observables.

    labels: None (unrestricted post-processing) or a list, one entry per observable, of outcome labels
    to which the estimator of that observable is restricted (see ``coarse_grain``).
    Returns {'cost': max_k, 'per_observable': [..]}."""
    per = []
    for k, A in enumerate(observables):
        E = effects if labels is None else coarse_grain(effects, labels[k])
        per.append(min_second_moment(E, A))
    return {"cost": float(max(per)), "per_observable": [float(v) for v in per]}


def second_moment(effects: list[np.ndarray], f, rho: np.ndarray | None = None) -> float:
    """Second moment Tr(rho sum f(o)^2 E_o) of the estimator f (worst case over states if rho is None)."""
    M = sum(fo ** 2 * E for fo, E in zip(f, effects))
    if rho is None:
        return float(np.linalg.eigvalsh((M + M.conj().T) / 2).max())
    return float(np.real(np.trace(rho @ M)))


def is_unbiased(effects: list[np.ndarray], f, A: np.ndarray, tol: float = 1e-9) -> bool:
    return bool(np.abs(sum(fo * E for fo, E in zip(f, effects)) - A).max() < tol)
