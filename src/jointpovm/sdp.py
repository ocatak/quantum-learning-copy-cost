"""Joint-measurability threshold eta* by semidefinite programming (needs cvxpy).

Thin wrapper around ``copycost.sdp.solve_joint_sharpness`` (the single implementation of the
program in this repository) with tight Clarabel tolerances (1e-10), as used for the appendix.
"""
from __future__ import annotations

from copycost.sdp import solve_joint_sharpness

TIGHT = {"tol_gap_abs": 1e-10, "tol_gap_rel": 1e-10, "tol_feas": 1e-10}


def eta_star(observables) -> float:
    return solve_joint_sharpness(list(observables), clarabel_opts=TIGHT)
