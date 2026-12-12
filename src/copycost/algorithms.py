"""Algorithms 1-6 of "The Copy Cost of Incompatibility", implemented line by line on explicit operators
and POVMs (dense matrices, small dimensions) with exact Born-rule sampling.

    Algorithm 1  compute_cover      ComputeCover: measurement schedule behind kappa (offline, no data)
    Algorithm 2  cover_learner      CoverLearner: empirical risk minimisation on a measurement schedule
    Algorithm 3  contrast_learner   ContrastLearner: median-of-means estimates of all risk differences
    Algorithm 4  contrast_test      ContrastTest: selection between two candidates (quantum A/B test)
    Algorithm 5  bandit_select      BanditSelect: MOSS selection on the tilted family
    Algorithm 6  block_select       BlockSelect: adaptive selection on anticommuting blocks

Variable names follow the pseudocode (``eta_C``, ``F_C``, ``w``, ``kappa_w``, ``T``, ``S``, ``n_b``, ``Zbar``,
``gamma``, ``N``, ``r_hat``, ``I``, ...). Comments ``# line n`` refer to the numbered lines of the algorithm box.

Sampling oracle. A distribution D on pairs (rho, y) is a ``Distribution`` (finitely many pairs). One
"draw a fresh example; measure one copy of rho with a POVM; observe the outcome" step samples the pair, then the
outcome o with probability Tr(E_o rho) (Born rule). Where the pseudocode repeats this step n times independently
(Algorithms 2, 3, 4) the n steps are drawn in one vectorised call, which has the same law.
Numerical conventions (not in the pseudocode): ties in an argmax are broken uniformly at random using ``rng``;
probabilities Tr(E_o rho) are clipped at 0 and renormalised, because the effects of an SDP solution are positive
only up to the solver tolerance.
"""
from __future__ import annotations

import itertools
import math
import warnings
from dataclasses import dataclass, field

import numpy as np

from .operators import is_commuting

TOL_W = 1e-9          # weights below this are treated as zero (LP solution noise)


# ================================================================== sampling oracle and Born rule

@dataclass
class Distribution:
    """A distribution D on pairs (rho, y): states[i] with label labels[i] and probability probs[i]
    (uniform if probs is None)."""
    states: list[np.ndarray]
    labels: list[int]
    probs: list[float] | None = None

    def __post_init__(self):
        n = len(self.states)
        if n == 0 or len(self.labels) != n:
            raise ValueError("need one label per state")
        p = np.full(n, 1.0 / n) if self.probs is None else np.asarray(self.probs, float)
        if len(p) != n or np.any(p < 0) or not np.isclose(p.sum(), 1.0):
            raise ValueError("probs must be a probability vector")
        self.probs = p / p.sum()
        self.labels = np.asarray(self.labels, float)
        self.states = [np.asarray(s) for s in self.states]

    def draw(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Indices of n fresh examples."""
        return rng.choice(len(self.probs), size=n, p=self.probs)

    def mu(self, A: list[np.ndarray]) -> np.ndarray:
        """mu_k = E[y Tr(A_k rho)] (eq. (risk))."""
        return np.array([sum(p * y * np.real(np.trace(Ak @ rho))
                             for p, y, rho in zip(self.probs, self.labels, self.states)) for Ak in A])


def effects_array(povm) -> np.ndarray:
    """Stack the effects of a POVM given as a list or a dict {outcome: E}; checks E >= 0 (up to 1e-6) and sum E = I."""
    E = np.array(list(povm.values()) if isinstance(povm, dict) else list(povm))
    d = E.shape[-1]
    if np.abs(E.sum(0) - np.eye(d)).max() > 1e-6:
        raise ValueError("effects do not sum to the identity")
    if min(np.linalg.eigvalsh(e).min() for e in E) < -1e-6:
        raise ValueError("effects are not positive semidefinite")
    return E


def born_probs(E: np.ndarray, states: list[np.ndarray]) -> np.ndarray:
    """Matrix P[s, o] = Tr(E_o rho_s), clipped at 0 and renormalised row by row."""
    P = np.real(np.einsum("oij,sji->so", E, np.array(states)))
    P = np.clip(P, 0, None)
    return P / P.sum(1, keepdims=True)


def observe(dist: Distribution, E: np.ndarray, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """n times: draw a fresh example (rho, y) ~ D, measure one copy of rho with the POVM E, observe the outcome
    index o. Returns the labels y (n,) and outcome indices o (n,)."""
    s = dist.draw(n, rng)
    P = born_probs(E, dist.states)
    o = (np.cumsum(P[s], axis=1) < rng.random(n)[:, None]).sum(1)      # inverse-CDF sampling of Tr(E_o rho)
    return dist.labels[s], np.minimum(o, E.shape[0] - 1)


def _argmax(x: np.ndarray, rng: np.random.Generator) -> int:
    """Index of the maximum, ties broken uniformly at random."""
    return int(rng.choice(np.flatnonzero(x == x.max())))


def excess_risk(mu: np.ndarray, k: int) -> float:
    """Ex(k) = (max_l mu_l - mu_k)/2 (eq. (risk))."""
    return float((np.max(mu) - mu[k]) / 2)


# ================================================================== Algorithm 1: ComputeCover

def check_binary_observables(A, tol: float = 1e-8) -> list[np.ndarray]:
    """A nonempty list of Hermitian matrices of equal shape with A^2 = I; ValueError otherwise."""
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


def joint_sharpness_sdp(A: list[np.ndarray]) -> tuple[float, dict[tuple, np.ndarray]]:
    """Semidefinite program of Definition 3: maximise eta s.t. F_b >= 0, sum_b F_b = I and
    sum_{b: b_k = +1} F_b = (I + eta A_k)/2 for all k. Solved with cvxpy: Clarabel first; if its status is not
    optimal, SCS at eps = 1e-9; if that is not optimal either, RuntimeError. Returns (eta, {b: F_b})."""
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
        prob.solve(solver=cp.CLARABEL)
        if prob.status != cp.OPTIMAL:
            prob.solve(solver=cp.SCS, eps=1e-9, max_iters=200000)
    if prob.status != cp.OPTIMAL:
        raise RuntimeError(f"joint-measurability SDP ended with status {prob.status}")
    return float(eta.value), {b: np.asarray(F[b].value) for b in outs}


@dataclass
class Cover:
    """Output of Algorithm 1: weights w_C > 0, cost kappa_w = sum_C w_C, and (eta_C, F^(C)) for every C with w_C > 0.
    F[C] maps b in {+-1}^C (tuple ordered as C) to the effect F^(C)_b."""
    K: int
    w: dict[tuple, float]
    kappa_w: float
    eta: dict[tuple, float]
    F: dict[tuple, dict[tuple, np.ndarray]] = field(repr=False)


def compute_cover(A: list[np.ndarray], groups=None) -> Cover:
    """Algorithm 1, ComputeCover. Input: observables A_1..A_K (``A[k]``) and candidate groups ``groups`` (subsets of
    range(K); default all nonempty subsets, which gives kappa; pass the contexts for the fractional chromatic number)."""
    A = check_binary_observables(A)
    K = len(A)
    if groups is None:
        groups = [C for r in range(1, K + 1) for C in itertools.combinations(range(K), r)]
    groups = [tuple(sorted(C)) for C in groups]
    if sorted({k for C in groups for k in C}) != list(range(K)):
        raise ValueError("the groups must cover every candidate (else the covering LP is infeasible)")
    d = A[0].shape[0]
    eta_C, F_C = {}, {}
    for C in groups:                                                     # line 1: for each C
        if is_commuting(A, C):                                           # line 2: A_k, k in C, pairwise commute
            eta_C[C] = 1.0                                               # line 3: eta_C <- 1,
            F_C[C] = {}
            for b in itertools.product([1, -1], repeat=len(C)):          #         F_b <- prod_k (I + b_k A_k)/2
                M = np.eye(d, dtype=complex)
                for bk, k in zip(b, C):
                    M = M @ (np.eye(d) + bk * A[k]) / 2
                F_C[C][b] = M
        else:                                                            # lines 4-5: else: semidefinite program
            eta_C[C], F_C[C] = joint_sharpness_sdp([A[k] for k in C])
    # line 6: w <- argmin { sum_C w_C : sum_{C contains k} w_C eta_C^2 >= 1 for all k, w >= 0 }   (linear program)
    from scipy.optimize import linprog
    M = np.zeros((K, len(groups)))
    for j, C in enumerate(groups):
        for k in C:
            M[k, j] = -eta_C[C] ** 2
    res = linprog(np.ones(len(groups)), A_ub=M, b_ub=-np.ones(K), bounds=[(0, None)] * len(groups))
    if res.status != 0:
        raise RuntimeError(res.message)
    w = {C: float(x) for C, x in zip(groups, res.x) if x > TOL_W}
    kappa_w = float(sum(w.values()))                                     # line 7: return w, kappa_w, {(eta_C, F^(C))}
    return Cover(K, w, kappa_w, {C: eta_C[C] for C in w}, {C: F_C[C] for C in w})


# ================================================================== Algorithm 2: CoverLearner

def cover_learner(B: int, cover: Cover, dist: Distribution, rng: np.random.Generator) -> int:
    """Algorithm 2, CoverLearner. Input: budget B, the output of Algorithm 1 (``cover``) and the sampling oracle
    (``dist``). Returns the selected index k_hat (0-based)."""
    K, kappa_w = cover.K, cover.kappa_w
    T = np.zeros(K)                                                      # line 1: T_k <- 0, S_k <- 0
    S = np.zeros(K)
    for C, w_C in cover.w.items():                                       # line 2: for each group C with w_C > 0
        eta_C = cover.eta[C]
        keys = list(cover.F[C])
        E = effects_array([cover.F[C][b] for b in keys])
        bvec = np.array(keys, float)                                     # b in {+-1}^C, one row per outcome
        n_C = int(math.floor(B * w_C / kappa_w + 1e-9))                  # line 3: for n_C = floor(B w_C / kappa_w) times
        y, o = observe(dist, E, n_C, rng)                                # line 4: draw example, measure with F^(C), observe b
        for i, k in enumerate(C):                                        # line 5: for each k in C
            T[k] += np.sum(eta_C ** 2 * y * bvec[o, i] / eta_C)          # line 6: T_k += eta_C^2 y b_k / eta_C
            S[k] += n_C * eta_C ** 2                                     #         S_k += eta_C^2
    mu_hat = np.divide(T, S, out=np.zeros(K), where=S > 0)               # line 7: mu_hat_k <- T_k / S_k (0 if k is never covered)
    return _argmax(mu_hat, rng)                                          # line 8: return an argmax_k mu_hat_k


# ================================================================== Algorithm 3: ContrastLearner

def random_pauli_scheme(P: list[np.ndarray], eps: float) -> tuple[np.ndarray, np.ndarray]:
    """Single-copy scheme of Theorem 4(ii) for the tilted family: measure a uniformly random P_k sharply.
    Outcomes o = (k, s) are indexed o = 2k (s = +1) and 2k + 1 (s = -1), E_o = (I + s P_k)/(2K), and
    f_ij(o) = (K sin(eps)/2) s ([k = i] - [k = j]), so that sum_o f_ij(o) E_o = D_ij = sin(eps)(P_i - P_j)/2.
    Returns (E, f) with E of shape (2K, d, d) and f of shape (K, K, 2K)."""
    K, d = len(P), P[0].shape[0]
    E = np.array([(np.eye(d) + s * Pk) / (2 * K) for Pk in P for s in (1, -1)])
    f = np.zeros((K, K, 2 * K))
    for i in range(K):
        for j in range(K):
            for k in range(K):
                for a, s in enumerate((1, -1)):
                    f[i, j, 2 * k + a] = K * np.sin(eps) / 2 * s * ((k == i) - (k == j))
    return E, f


def scheme_cost(E: np.ndarray, f: np.ndarray) -> float:
    """c_E = max_{i,j} sup_rho E_rho[f_ij^2] = max_{i,j} lambda_max(sum_o f_ij(o)^2 E_o) (Definition 5)."""
    K = f.shape[0]
    return float(max(np.linalg.eigvalsh(np.einsum("o,oab->ab", f[i, j] ** 2, E)).max()
                     for i in range(K) for j in range(K) if i != j))


def contrast_learner(B: int, delta: float, E: np.ndarray, f: np.ndarray, dist: Distribution,
                     rng: np.random.Generator) -> int:
    """Algorithm 3, ContrastLearner. Input: budget B, confidence delta, a single-copy scheme (E, f) with
    f[i, j, o] = f_ij(o) for i < j, and the sampling oracle. Returns the selected index k_hat (0-based).
    Needs n = floor(B / n_b) >= 1 (Lemma 2 assumes B >= 2 n_b)."""
    K = f.shape[0]
    n_b = int(math.ceil(8 * math.log(K ** 2 / delta)))                   # line 1: number of blocks
    n = B // n_b                                                         #         size of blocks
    if n < 1:
        raise ValueError(f"budget B={B} is below the number of blocks n_b={n_b}")
    iu = np.triu_indices(K, 1)
    Zbar = np.zeros((n_b, K, K))
    for r in range(n_b):                                                 # line 2: for r = 1..n_b
        y, o = observe(dist, E, n, rng)                                  # line 3: n fresh examples, outcomes o_1..o_n
        c = np.bincount(o, weights=y, minlength=E.shape[0])              #         c_o = sum_t y_t [o_t = o]
        Zbar[r][iu] = (f[iu] @ c) / n                                    # line 4: Zbar_ij = (1/n) sum_t y_t f_ij(o_t), i<j
    gamma = np.zeros((K, K))
    gamma[iu] = np.median(Zbar[:, iu[0], iu[1]], axis=0)                 # line 5: gamma_ij = median_r Zbar_ij (midpoint if n_b even)
    gamma = gamma - gamma.T                                              #         gamma_ji = -gamma_ij, gamma_ii = 0
    return _argmax(gamma.min(axis=1), rng)                               # line 6: return argmax_i min_j gamma_ij


# ================================================================== Algorithm 4: ContrastTest

def contrast_test(B: int, D: np.ndarray, dist: Distribution, rng: np.random.Generator) -> int:
    """Algorithm 4, ContrastTest. Input: budget B, the contrast D = (A_1 - A_2)/2 and the sampling oracle.
    Measures the spectral projectors of D = sum_lambda lambda Pi_lambda. Returns 1 or 2 (as in the paper)."""
    lam, U = np.linalg.eigh(D)                                           # D = sum_lambda lambda Pi_lambda
    values, inv = np.unique(np.round(lam, 9), return_inverse=True)       # group degenerate eigenvalues
    E = np.array([sum(np.outer(U[:, i], U[:, i].conj()) for i in np.flatnonzero(inv == g))
                  for g in range(len(values))])
    y, o = observe(dist, E, B, rng)                                      # lines 2-3: for t = 1..B: fresh example, measure {Pi_lambda}
    S = float(np.sum(y * values[o]))                                     # lines 1, 4: S <- 0; S <- S + y_t lambda_t
    if S > 0:                                                            # line 5: return 1 if S > 0; 2 if S < 0; fair coin if S = 0
        return 1
    if S < 0:
        return 2
    return 1 + int(rng.random() < 0.5)                                   #         fair coin flip if S = 0


# ================================================================== Algorithm 5: BanditSelect

def bandit_select(B: int, P: list[np.ndarray], dist: Distribution, rng: np.random.Generator) -> int:
    """Algorithm 5, BanditSelect. Input: budget B >= K, the strings P_1..P_K and the sampling oracle. Measures P_{I_t}
    sharply on one copy per round; MOSS index; returns I_tau for tau uniform on [B] (0-based arm)."""
    K = len(P)
    if B < K:
        raise ValueError("Algorithm 5 needs B >= K")
    plus = np.array([born_probs(effects_array([(np.eye(p.shape[0]) + p) / 2, (np.eye(p.shape[0]) - p) / 2]),
                                dist.states)[:, 0] for p in P]).T      # Pr[b = +1 | state s, P_k]
    N = np.zeros(K)                                                      # line 1: N_k <- 0, r_hat_k <- 0
    r_hat = np.zeros(K)
    I = np.zeros(B, int)
    for t in range(1, B + 1):                                            # line 2: for t = 1..B
        if t <= K:                                                       # line 3: pull every arm once
            I[t - 1] = t - 1
        else:                                                            # line 4: else: MOSS index
            index = r_hat + np.sqrt(np.maximum(np.log(B / (K * N)), 0) / N)
            I[t - 1] = _argmax(index, rng)
        k = I[t - 1]
        s = dist.draw(1, rng)[0]                                         # line 5: fresh example, measure P_{I_t} sharply, observe b_t
        b = 1.0 if rng.random() < plus[s, k] else -1.0
        reward = (1 + dist.labels[s] * b) / 2                            # line 6: update N, r_hat with the reward (1 + y_t b_t)/2
        N[k] += 1
        r_hat[k] += (reward - r_hat[k]) / N[k]
    tau = int(rng.integers(0, B))                                        # line 7: tau uniform in [B]; return I_tau
    return int(I[tau])


# ================================================================== Algorithm 6: BlockSelect

def commuting_joint_povm(obs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Exact joint reading of m pairwise-commuting binary observables on one copy (a context, Algorithm 1 line 3):
    effects F_b = prod_j (I + b_j A_j)/2 for b in {+-1}^m. Returns the effects (2^m, d, d) and the outcomes b (2^m, m).
    The marginal law of b_j is that of a sharp measurement of A_j alone."""
    obs = [np.asarray(a) for a in obs]
    if not is_commuting(obs, range(len(obs))):
        raise ValueError("the observables do not commute pairwise")
    d = obs[0].shape[0]
    outcomes = np.array(list(itertools.product([1, -1], repeat=len(obs))), float)
    effects = []
    for b in outcomes:
        F = np.eye(d, dtype=complex)
        for bj, Aj in zip(b, obs):
            F = F @ (np.eye(d) + bj * Aj) / 2
        effects.append(F)
    return effects_array(effects), outcomes


def _moss_arm(t: int, N: np.ndarray, r_hat: np.ndarray, horizon: int, rng: np.random.Generator) -> int:
    """The MOSS rule of Algorithm 5 (lines 3-4) with len(N) arms and the given horizon, in round t = 1, 2, ...:
    every arm once, then the arm with the largest index r_hat + sqrt(max(log(horizon/(G N)), 0)/N)."""
    G = len(N)
    if t <= G:
        return t - 1
    return _argmax(r_hat + np.sqrt(np.maximum(np.log(horizon / (G * N)), 0) / N), rng)


def block_select(B: int, A: list[np.ndarray], m: int, G: int, dist: Distribution, rng: np.random.Generator,
                 winner: str = "last_half") -> int:
    """Algorithm 6, BlockSelect. Input: budget B >= 2, the candidates A[j*G + i] = A_{j,i} of H_{m,G} (as returned by
    ``operators.block_family``) and the sampling oracle. Stage 1 runs one MOSS bandit per block; in every round the m
    chosen candidates, one per block, are read exactly on the same copy. Stage 2 reads the m block winners exactly on
    fresh copies and returns the one with the largest sum of y_t b_{j,t}. Returns the index j*G + i (0-based).

    winner = 'last_half' is the algorithm as stated: the winner of a block is its play in a round tau drawn uniformly
    from the last ceil(B1/2) rounds. Two variants of line 6 are provided for the simulations: 'uniform' draws tau from
    all B1 rounds (Proposition 4(iii) then holds with the constant 70 instead of 139), and 'most_played' keeps the arm
    played most often (not covered by Proposition 4(iii))."""
    if len(A) != m * G:
        raise ValueError("need m*G candidates")
    if B < 2:
        raise ValueError("Algorithm 6 needs B >= 2")
    if winner not in ("uniform", "last_half", "most_played"):
        raise ValueError(winner)
    B1, B2 = -(-B // 2), B // 2                                          # line 1: B1 <- ceil(B/2), B2 <- floor(B/2)
    N = np.zeros((m, G))                                                 # pulls and mean reward of arm i in block j
    r_hat = np.zeros((m, G))
    I = np.zeros((B1, m), int)
    readings: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}

    def reading(arms: tuple) -> tuple[np.ndarray, np.ndarray]:
        """Born probabilities P[s, o] and outcomes b[o] of the exact joint reading of A_{j, arms[j]}, j = 1..m."""
        if arms not in readings:
            E, b = commuting_joint_povm([A[j * G + i] for j, i in enumerate(arms)])
            readings[arms] = (born_probs(E, dist.states), b)
        return readings[arms]

    for t in range(1, B1 + 1):                                           # line 2: for t = 1..B1
        arms = tuple(_moss_arm(t, N[j], r_hat[j], B1, rng) for j in range(m))   # line 3: MOSS rule in every block
        I[t - 1] = arms                                                  #         (if B1 < G only arms 1..B1 are pulled)
        P, b = reading(arms)
        s = dist.draw(1, rng)[0]                                         # line 4: fresh example; read the m candidates on one copy
        o = min(int((np.cumsum(P[s]) < rng.random()).sum()), len(b) - 1)
        reward = (1 + dist.labels[s] * b[o]) / 2                         # line 5: block j gets the reward (1 + y_t b_{j,t})/2
        for j, i in enumerate(arms):
            N[j, i] += 1
            r_hat[j, i] += (reward[j] - r_hat[j, i]) / N[j, i]
    if winner == "most_played":                                          # variant of line 6: the most-played arm of every block
        winners = tuple(_argmax(N[j], rng) for j in range(m))
    else:                                                                # line 6: tau uniform in the last ceil(B1/2) rounds;
        first = 0 if winner == "uniform" else B1 - (-(-B1 // 2))         #         winner of block j is I_{j,tau} ('uniform': all rounds)
        tau = int(rng.integers(first, B1))
        winners = tuple(int(i) for i in I[tau])
    E, b = commuting_joint_povm([A[j * G + i] for j, i in enumerate(winners)])
    y, o = observe(dist, E, B2, rng)                                     # lines 7-8: B2 fresh examples; read the m winners
    S = (y[:, None] * b[o]).sum(0) if B2 > 0 else np.zeros(m)            # line 9: j_hat <- argmax_j sum_t y_t b_{j,t}
    j_hat = _argmax(S, rng)
    return int(j_hat * G + winners[j_hat])                               #         return (j_hat, winner of block j_hat)
