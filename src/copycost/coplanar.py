"""Coplanar family (experiment E3 = Q7 of the paper).

m qubits; on every qubit L observables in the XZ-plane at angles phi_l = l pi / L (l = 0..L-1):
    A_{j,l} = cos(phi_l) Z_j + sin(phi_l) X_j,   Bloch vector n_l = (sin phi_l, 0, cos phi_l).
K = mL candidates and cover number G = L (observables on different qubits commute; any two directions
on one qubit do not). Three single-copy strategies, applied to every qubit of every copy:

  grouping          round robin over L contexts; context l measures n_l.sigma sharply on every qubit;
                    statistic y o. Per-candidate worst-case second moment (B Var at mu = 0): L.
  kappa-joint       a joint POVM of the L directions at the threshold sharpness eta*_L with binary
                    outcomes b_l; statistic y b_l / eta. Second moment 1/eta^2 (= 9/4 for L = 3).
                    Construction: draw u uniformly from L axes (angles i pi/L for odd L, (i + 1/2) pi/L
                    for even L), measure u.sigma (outcome o), report b_l = o sign(n_l . u). Its
                    sharpness is (1/L) sum_i |n_l . u_i| = 1/(L sin(pi/(2L))) for every l; the SDP
                    threshold eta*_L agrees numerically (``eta_sdp``).
  random direction  draw u uniformly from M equally spaced axes in [0, pi) of the XZ-plane (M = 24 by
                    default; any M >= 2 gives E[u u^T] = I_2/2 exactly), measure u.sigma (outcome o);
                    linear statistic 2 y o (u . n_l). Unbiased with second moment 4 E[(u.n)^2] = 2 for
                    every state and every L.

Random instances (selection): y uniform, rho_y = tensor_j (I + y r_j.sigma)/2 with r_j uniform in the
disc of radius 0.6 in the XZ-plane, so mu_{j,l} = r_j . n_l. Labels are folded into the outcomes
(y o has the law of measuring the Bloch vector r_j), and qubits are independent given the label, so
per-qubit outcome counts are exact: binomial per context (grouping), multinomial over the 2L or 2M
cells (u_i, o) (joint, random direction).
"""
from __future__ import annotations

import numpy as np

from .operators import X, Z

LEARNERS = ("grouping", "joint", "random")
LINEAR_LEARNERS = ("grouping_linear", "joint_linear")    # same measurements, linear post-processing
M_DEFAULT = 24
RADIUS = 0.6


def angles(L: int) -> np.ndarray:
    return np.arange(L) * np.pi / L


def directions(L: int) -> np.ndarray:
    """(L, 2) in-plane Bloch vectors n_l = (x, z) = (sin phi_l, cos phi_l)."""
    a = angles(L)
    return np.stack([np.sin(a), np.cos(a)], 1)


def observables(L: int) -> list[np.ndarray]:
    return [np.cos(p) * Z + np.sin(p) * X for p in angles(L)]


def sigma(u) -> np.ndarray:
    """u.sigma for an in-plane vector u = (x, z)."""
    return u[0] * X + u[1] * Z


def joint_axes(L: int) -> np.ndarray:
    """(L, 2) measurement axes of the kappa-joint POVM."""
    off = 0.0 if L % 2 else 0.5
    a = (np.arange(L) + off) * np.pi / L
    return np.stack([np.sin(a), np.cos(a)], 1)


def random_axes(M: int = M_DEFAULT) -> np.ndarray:
    a = np.arange(M) * np.pi / M
    return np.stack([np.sin(a), np.cos(a)], 1)


def eta_closed_form(L: int) -> float:
    return float(1 / (L * np.sin(np.pi / (2 * L))))


def eta_joint(L: int) -> float:
    """Sharpness of the kappa-joint construction, (1/L) sum_i |n_0 . u_i| (the same for every l)."""
    return float(np.mean(np.abs(joint_axes(L) @ directions(L)[0])))


def eta_sdp(L: int) -> float:
    from .sdp import eta_star
    return eta_star(observables(L))


def axis_povm(axes: np.ndarray) -> tuple[list[np.ndarray], list[tuple[int, int]]]:
    """Effects (1/n)(I + o u_i.sigma)/2 of 'measure a uniformly random axis' and their labels (i, o)."""
    n = len(axes)
    I = np.eye(2)
    eff, lab = [], []
    for i, u in enumerate(axes):
        for o in (1, -1):
            eff.append((I + o * sigma(u)) / (2 * n))
            lab.append((i, o))
    return eff, lab


def joint_table(L: int) -> np.ndarray:
    """(2L, L) reported outcomes b_l for every cell (i, o) of the kappa-joint POVM."""
    S = np.sign(joint_axes(L) @ directions(L).T)                 # (i, l)
    return np.concatenate([[S[i], -S[i]] for i in range(L)])


def random_table(L: int, M: int = M_DEFAULT) -> np.ndarray:
    """(2M, L) linear statistic 2 o (u_i . n_l) for every cell (i, o)."""
    D = 2 * random_axes(M) @ directions(L).T
    return np.concatenate([[D[i], -D[i]] for i in range(M)])


def linear_table(axes: np.ndarray, L: int) -> np.ndarray:
    """(2n, L) linear statistic 2 o (u_i . n_l) for the cells (i, o) of 'measure a uniformly random
    axis u_i' (unbiased with second moment 2 whenever (1/n) sum_i u_i u_i^T = I_2/2)."""
    D = 2 * axes @ directions(L).T
    return np.concatenate([[D[i], -D[i]] for i in range(len(axes))])


def grouping_povm(L: int) -> tuple[list[np.ndarray], list[tuple[int, int]]]:
    """Grouping as a POVM: context l (probability 1/L) measured sharply."""
    return axis_povm(directions(L))


def second_moments(L: int, M: int = M_DEFAULT) -> dict:
    """Per-candidate worst-case second moments of the three learners' statistics (closed forms)."""
    return {"grouping": float(L), "joint": 1 / eta_joint(L) ** 2, "random": 2.0}


def second_moment_mc(L: int, learner: str, r: np.ndarray, rng: np.random.Generator, n: int = 200_000,
                     M: int = M_DEFAULT) -> np.ndarray:
    """Monte Carlo second moment of every candidate's per-copy statistic on the qubit state with
    in-plane Bloch vector r (label folded in). For grouping the per-copy statistic is L y o [context = l]."""
    if learner == "grouping":
        ctx = rng.integers(0, L, n)
        p = (1 + directions(L)[ctx] @ r) / 2
        o = np.where(rng.random(n) < p, 1, -1)
        z = L * o[:, None] * (ctx[:, None] == np.arange(L))
        return (z ** 2).mean(0)
    axes, table = (joint_axes(L), joint_table(L) / eta_joint(L)) if learner == "joint" else \
        (random_axes(M), random_table(L, M))
    i = rng.integers(0, len(axes), n)
    o = np.where(rng.random(n) < (1 + axes[i] @ r) / 2, 1, -1)
    z = table[2 * i + (o < 0)]
    return (z ** 2).mean(0)


def instances(rng: np.random.Generator, n_inst: int, m: int = 10, radius: float = RADIUS) -> np.ndarray:
    """(n_inst, m, 2) in-plane Bloch vectors, uniform in the disc of the given radius."""
    phi = rng.random((n_inst, m)) * 2 * np.pi
    rad = radius * np.sqrt(rng.random((n_inst, m)))
    return np.stack([rad * np.sin(phi), rad * np.cos(phi)], -1)


def estimates(R: np.ndarray, B: int, L: int, learner: str, T: int, rng: np.random.Generator,
              M: int = M_DEFAULT) -> np.ndarray:
    """Estimates mu_hat (T, n_inst, m, L) from B copies for instances R (n_inst, m, 2)."""
    if int(B) != B or B < 1:
        raise ValueError(f"budget must be a positive integer, got {B!r}")
    if L < 1:
        raise ValueError(f"need L >= 1, got {L}")
    n_inst, m, _ = R.shape
    if learner == "grouping":
        n = np.full(L, B // L)
        n[:B % L] += 1
        p = (1 + R @ directions(L).T) / 2                         # (n_inst, m, L)
        S = rng.binomial(np.broadcast_to(n, (T, n_inst, m, L)), np.broadcast_to(p, (T, n_inst, m, L)))
        return (2 * S - n) / np.maximum(n, 1)
    if learner == "joint":
        axes, table, scale = joint_axes(L), joint_table(L), 1 / (B * eta_joint(L))
    elif learner == "random":
        axes, table, scale = random_axes(M), random_table(L, M), 1 / B
    elif learner == "grouping_linear":       # random context n_l per copy, linear estimator over all contexts
        axes = directions(L); table, scale = linear_table(axes, L), 1 / B
    elif learner == "joint_linear":          # kappa-joint axes, linear estimator instead of b_l / eta
        axes = joint_axes(L); table, scale = linear_table(axes, L), 1 / B
    else:
        raise ValueError(learner)
    pu = (1 + R @ axes.T) / 2 / len(axes)                         # (n_inst, m, n_axes): P(axis i, o = +1)
    probs = np.stack([pu, 1 / len(axes) - pu], -1).reshape(n_inst, m, 2 * len(axes))
    N = rng.multinomial(B, probs, size=(T, n_inst, m))
    return N @ table * scale


def mean_excess(R: np.ndarray, B: int, L: int, learner: str, T: int, rng: np.random.Generator,
                M: int = M_DEFAULT) -> tuple[float, float]:
    """Mean excess risk (max mu - mu_selected)/2 over instances and trials, and its standard error
    over instances."""
    n_inst, m, _ = R.shape
    mu = (R @ directions(L).T).reshape(n_inst, m * L)
    est = estimates(R, B, L, learner, T, rng, M).reshape(T, n_inst, m * L)
    est = est + 1e-9 * rng.random(est.shape)
    pick = est.argmax(-1)                                         # (T, n_inst)
    ex = (mu.max(1)[None, :] - np.take_along_axis(mu, pick.T, 1).T) / 2
    per_inst = ex.mean(0)
    return float(per_inst.mean()), float(per_inst.std(ddof=1) / np.sqrt(n_inst))
