"""Tilted family (experiment E2 = Q6 of the paper; Theorem 5 of the paper).

Z_0, P_1, ..., P_K are pairwise anticommuting Pauli strings on N = ceil(K/2) qubits (Jordan-Wigner:
P_k = the first K Majorana strings, Z_0 = the parity Z^{(x)N}). Candidates
    A_k = cos(eps) Z_0 + sin(eps) P_k,   A_k^2 = I,   eps = 1/K by default.
Hard instance J: label y = 1 and rho_J = (I + t P_J)/2^N, so mu_k = Tr(A_k rho_J) = t sin(eps) [k = J]
(distinct Pauli strings are trace-orthogonal). The excess risk of any k != J is t sin(eps)/2.

Learners (budget B, one copy at a time); by symmetry J = 0 in the simulations:
  contrast  each copy: draw k uniformly from 1..K and measure P_k sharply. Estimate Tr(P_k rho) by the
            sample mean of the outcomes of the copies that measured P_k (0 if there are none); select
            the argmax. mu_k - mu_l = sin(eps) (Tr(P_k rho) - Tr(P_l rho)), so this ranks the candidates.
  grouped   each A_k measured sharply on B/K copies (G = K contexts; the B mod K extra copies go to a
            uniformly random set of candidates); argmax of the sample means.
  mom       Algorithm 5 of the paper (median-of-means estimates of all contrasts from the random-P_k
            scheme, max-min rule), the learner analysed in Theorem 5(ii) (``correct_mom``).
  joint     the kappa-cover measurement: with probability p measure Z_0 sharply and report b_k = z for
            every k; otherwise measure the joint POVM E_s = (I + sum_k s_k P_k/sqrt K)/2^K of P_1..P_K and
            report b_k = s_k. Every A_k then has the marginal (I + eta A_k)/2 with
                eta = 1/(cos eps + sqrt(K) sin eps),   p = eta cos eps    (``kappa_cover_params``).
            Statistic y b_k / eta per copy, argmax of the sums.

Exact count laws (why no state vectors are needed). Copies are i.i.d., so counts are sufficient.
  contrast  (k, o) per copy: k uniform, o = +-1 with mean t[k = J]: counts are multinomial in k and
            binomial in o given the counts.
  grouped   sharp A_k on rho_J has mean t sin(eps)[k = J]: independent binomials.
  joint     the number of P-copies is Bin(B, 1 - p). On a P-copy, Tr(E_s rho_J) = 2^-K (1 + t s_J/sqrt K)
            factorises into K independent coordinates (s_J with mean t/sqrt K, the others fair), so the K
            coordinate sums are independent binomials given the number of P-copies. On a Z-copy the
            outcome is a fair coin (Tr(Z_0 rho_J) = 0) and is added to every candidate alike.
``success_born`` checks these laws for small K by sampling every copy from the explicit operators.

The module also gives the one-copy bound sum_J KL(q_0 || q_J) <= 2 t^2 used in the proof of Theorem 5(iii)
(``kl_sum``) and its consequence for selection: for t = (1/4) sqrt(K/B) every learner (adaptive or not) has average success
at most 1/K + 1/4, so with probability >= 1/2 its excess risk is >= (sin eps / 8) sqrt(K/B).
"""
from __future__ import annotations

import itertools
import math

import numpy as np

from .operators import anticommuting_set

LEARNERS = ("contrast", "grouped", "joint")
T_DEFAULT = 0.3


def n_qubits(K: int) -> int:
    return math.ceil(K / 2)


def default_eps(K: int) -> float:
    return 1.0 / K


def operators(K: int) -> tuple[np.ndarray, list[np.ndarray]]:
    """(Z_0, [P_1..P_K]) as dense matrices on N = ceil(K/2) qubits (small K only)."""
    ops = anticommuting_set(n_qubits(K))
    return ops[-1], ops[:K]


def candidates(K: int, eps: float | None = None) -> list[np.ndarray]:
    eps = default_eps(K) if eps is None else eps
    Z0, P = operators(K)
    return [np.cos(eps) * Z0 + np.sin(eps) * Pk for Pk in P]


def kappa_cover_params(K: int, eps: float | None = None) -> tuple[float, float]:
    """(eta, p): sharpness of every A_k under the kappa-cover measurement and the Z_0 probability."""
    K = _check_K(K)
    eps = default_eps(K) if eps is None else eps
    eta = 1.0 / (np.cos(eps) + np.sqrt(K) * np.sin(eps))
    return float(eta), float(eta * np.cos(eps))


def kappa_cover_povm(K: int, eps: float | None = None) -> dict[tuple, np.ndarray]:
    """Explicit effects F_b, b in {+-1}^K, of the kappa-cover measurement (small K only)."""
    eta, p = kappa_cover_params(K, eps)
    Z0, P = operators(K)
    d = Z0.shape[0]
    I = np.eye(d)
    F = {}
    for b in itertools.product([1, -1], repeat=K):
        e = (1 - p) * (I + sum(bk * Pk for bk, Pk in zip(b, P)) / np.sqrt(K)) / 2 ** K
        if all(v == 1 for v in b):
            e = e + p * (I + Z0) / 2
        if all(v == -1 for v in b):
            e = e + p * (I - Z0) / 2
        F[b] = e
    return F


def instance(K: int, J: int, t: float) -> np.ndarray:
    _, P = operators(K)
    d = P[0].shape[0]
    return (np.eye(d) + t * P[J]) / d


# ---------------------------------------------------------------- selection by counts (exact laws)

def _argmax_is_zero(S: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    S = S + 1e-9 * rng.random(S.shape)                    # uniform tie-breaking
    return S.argmax(1) == 0


def success(B: int, K: int, learner: str, rng: np.random.Generator, T: int = 4000,
            t: float = T_DEFAULT, eps: float | None = None) -> float:
    """Pr[selected = J] on the hard instance J (= candidate 0), T Monte Carlo trials."""
    return float(np.mean(correct(B, K, learner, rng, T, t, eps)))


def correct(B: int, K: int, learner: str, rng: np.random.Generator, T: int = 4000,
            t: float = T_DEFAULT, eps: float | None = None) -> np.ndarray:
    """Boolean array (T,): did trial i select J?"""
    K = _check_K(K)
    if int(B) != B or B < 1:
        raise ValueError(f"budget must be a positive integer, got {B!r}")
    if not 0 <= t <= 1:
        raise ValueError(f"t must lie in [0, 1] (rho_J must be a state), got {t}")
    eps = default_eps(K) if eps is None else eps
    B = int(B)
    if learner == "contrast":
        n = rng.multinomial(B, np.full(K, 1.0 / K), size=T)          # copies per P_k
        p = np.full(K, 0.5)
        p[0] = (1 + t) / 2
        S = rng.binomial(n, np.broadcast_to(p, (T, K)))
        est = np.where(n > 0, (2 * S - n) / np.maximum(n, 1), 0.0)
        return _argmax_is_zero(est, rng)
    if learner == "grouped":
        n = np.full((T, K), B // K)
        if B % K:
            n += rng.random((T, K)).argsort(1) < B % K                # random candidates get the extras
        p = np.full(K, 0.5)
        p[0] = (1 + t * np.sin(eps)) / 2
        S = rng.binomial(n, np.broadcast_to(p, (T, K)))
        est = np.where(n > 0, (2 * S - n) / np.maximum(n, 1), 0.0)
        return _argmax_is_zero(est, rng)
    if learner == "joint":
        eta, pz = kappa_cover_params(K, eps)
        nP = rng.binomial(B, 1 - pz, T)                               # copies on the joint POVM of the P_k
        nZ = B - nP
        zsum = 2 * rng.binomial(nZ, 0.5) - nZ                         # Z_0 outcomes, common to every k
        p = np.full(K, 0.5)
        p[0] = (1 + t / np.sqrt(K)) / 2
        S = rng.binomial(np.broadcast_to(nP[:, None], (T, K)), np.broadcast_to(p, (T, K)))
        est = (zsum[:, None] + 2 * S - nP[:, None]) / eta             # sum of y b_k / eta over all copies
        return _argmax_is_zero(est, rng)
    raise ValueError(learner)


def mom_blocks(K: int, delta: float) -> int:
    """Number of blocks m = ceil(8 log(K^2/delta)) of Algorithm 5."""
    return int(math.ceil(8 * math.log(K ** 2 / delta)))


def correct_mom(B: int, K: int, rng: np.random.Generator, T: int = 4000, t: float = T_DEFAULT,
                eps: float | None = None, delta: float = 0.1, chunk: int = 250) -> np.ndarray:
    """Algorithm 5 of the paper (median-of-means contrast learner) with the random-P_k scheme of
    Theorem 5(ii). Boolean array (T,): did trial i select J (= candidate 0)?

    Each copy measures a uniformly random P_k sharply (outcome s); the unbiased contrast statistic is
    f_ij(k, s) = K sin(eps) s ([k = i] - [k = j]). The B copies are split into m = ceil(8 log(K^2/delta))
    blocks of n = floor(B/m) copies (the B mod m remaining copies are not used, as in the algorithm);
    gamma_ij = median over blocks of the block means (midpoint of the two middle values for even m);
    the learner returns argmax_i min_j gamma_ij (ties uniformly at random). Requires B >= 2m.
    Exact count law: per block, the counts over the 2K cells (k, s) are multinomial with probabilities
    (1 + t s [k = J]) / (2K)."""
    K = _check_K(K)
    eps = default_eps(K) if eps is None else eps
    m = mom_blocks(K, delta)
    if B < 2 * m:
        raise ValueError(f"Algorithm 5 needs B >= 2m = {2 * m} (got B={B})")
    n = B // m
    p = np.full((K, 2), 0.5 / K)
    p[0] = [(1 + t) / (2 * K), (1 - t) / (2 * K)]
    out = np.empty(T, bool)
    for a in range(0, T, chunk):
        Tc = min(chunk, T - a)
        N = rng.multinomial(n, p.ravel(), size=(Tc, m)).reshape(Tc, m, K, 2)
        S = (N[..., 0] - N[..., 1]).astype(float)                 # (Tc, m, K): sum of s per candidate
        Zb = (S[..., :, None] - S[..., None, :]) * (K * np.sin(eps) / n)   # block means of f_ij
        gam = np.median(Zb, axis=1)                                 # (Tc, K, K), antisymmetric, zero diagonal
        score = gam.min(-1)                                         # min_j gamma_ij (includes j = i: 0)
        out[a:a + Tc] = _argmax_is_zero(score, rng)
    return out


def success_mom(B: int, K: int, rng: np.random.Generator, T: int = 4000, t: float = T_DEFAULT,
                eps: float | None = None, delta: float = 0.1) -> float:
    return float(np.mean(correct_mom(B, K, rng, T, t, eps, delta)))


def success_grouped_exact(B: int, K: int, t: float = T_DEFAULT, eps: float | None = None) -> float:
    """Exact Pr[selected = J] for the grouped learner when K divides B (uniform tie-breaking):
    sum_s f_J(s) [F_0(s)^K - F_0(s-1)^K] / (K f_0(s)) over the count s of +1 outcomes."""
    from scipy import stats
    eps = default_eps(K) if eps is None else eps
    if B % K:
        raise ValueError("K must divide B")
    n = B // K
    s = np.arange(n + 1)
    f0 = stats.binom.pmf(s, n, 0.5)
    F0 = stats.binom.cdf(s, n, 0.5)
    F0m = np.concatenate([[0.0], F0[:-1]])
    fJ = stats.binom.pmf(s, n, (1 + t * np.sin(eps)) / 2)
    return float(np.sum(fJ * (F0 ** K - F0m ** K) / (K * f0)))


# ---------------------------------------------------------------- Born-rule check (small K)

def success_born(B: int, K: int, learner: str, rng: np.random.Generator, T: int = 2000,
                 t: float = T_DEFAULT, eps: float | None = None) -> float:
    """Pr[selected = J] by copy-by-copy sampling from the explicit measurement operators on rho_J
    (J = 0); the K outcomes of the joint measurement are drawn together. Small K only."""
    eps = default_eps(K) if eps is None else eps
    rho = instance(K, 0, t)
    Z0, P = operators(K)
    A = candidates(K, eps)
    d = rho.shape[0]
    I = np.eye(d)
    born = lambda E: float(np.real(np.trace(E @ rho)))
    B = int(B)
    if learner == "contrast":
        pplus = np.array([born((I + Pk) / 2) for Pk in P])
        k = rng.integers(0, K, size=(T, B))
        o = np.where(rng.random((T, B)) < pplus[k], 1, -1)
        S = np.zeros((T, K))
        n = np.zeros((T, K))
        for j in range(K):
            S[:, j] = np.sum(o * (k == j), 1)
            n[:, j] = np.sum(k == j, 1)
        est = np.where(n > 0, S / np.maximum(n, 1), 0.0)
        return float(np.mean(_argmax_is_zero(est, rng)))
    if learner == "grouped":
        pplus = np.array([born((I + Ak) / 2) for Ak in A])
        k = np.tile(np.arange(B) % K, (T, 1))
        perm = np.array([rng.permutation(K) for _ in range(T)])     # random order: extras to random candidates
        k = np.take_along_axis(perm, k, 1)
        o = np.where(rng.random((T, B)) < pplus[k], 1, -1)
        est = np.zeros((T, K))
        for j in range(K):
            n = np.sum(k == j, 1)
            est[:, j] = np.where(n > 0, np.sum(o * (k == j), 1) / np.maximum(n, 1), 0.0)
        return float(np.mean(_argmax_is_zero(est, rng)))
    if learner == "joint":
        F = kappa_cover_povm(K, eps)
        keys = list(F)
        probs = np.array([born(F[b]) for b in keys])
        probs = np.clip(probs, 0, None)
        probs /= probs.sum()
        idx = rng.choice(len(keys), size=(T, B), p=probs)          # one outcome b per copy
        counts = np.stack([np.sum(idx == i, 1) for i in range(len(keys))], 1)
        eta, _ = kappa_cover_params(K, eps)
        est = counts @ np.array(keys, float) / eta                # sum of y b_k / eta, y = 1
        return float(np.mean(_argmax_is_zero(est, rng)))
    raise ValueError(learner)


# ---------------------------------------------------------------- lower bound of Theorem 5(iii)

def kl_sum(effects: list[np.ndarray], P: list[np.ndarray], t: float) -> float:
    """sum_J KL(q_0 || q_J) for one POVM, q_0(o) = Tr(E_o)/d, q_J(o) = Tr(E_o (I + t P_J))/d."""
    d = P[0].shape[0]
    q0 = np.array([np.real(np.trace(E)) / d for E in effects])
    tot = 0.0
    for PJ in P:
        qJ = q0 + t * np.array([np.real(np.trace(E @ PJ)) / d for E in effects])
        m = q0 > 1e-15
        tot += float(np.sum(q0[m] * np.log(q0[m] / qJ[m])))
    return tot


def random_povm(d: int, n_out: int, rng: np.random.Generator, rank: int | None = None) -> list[np.ndarray]:
    """Random POVM with n_out effects: E_o = S^{-1/2} G_o^dag G_o S^{-1/2}, S = sum_o G_o^dag G_o,
    G_o complex Gaussian (rank x d)."""
    rank = d if rank is None else rank
    if rank * n_out < d:
        raise ValueError("need rank * n_out >= d for a complete POVM")
    Gs = [rng.normal(size=(rank, d)) + 1j * rng.normal(size=(rank, d)) for _ in range(n_out)]
    M = [G.conj().T @ G for G in Gs]
    w, U = np.linalg.eigh(sum(M))
    Sm = U @ np.diag(w ** -0.5) @ U.conj().T
    return [Sm @ m @ Sm for m in M]


def eigenbasis_povm(H: np.ndarray) -> list[np.ndarray]:
    _, U = np.linalg.eigh(H)
    return [np.outer(U[:, i], U[:, i].conj()) for i in range(U.shape[1])]


def _check_K(K: int) -> int:
    if int(K) != K or K < 2:
        raise ValueError(f"the tilted family needs an integer K >= 2, got {K!r}")
    return int(K)


def lower_bound_t(B: int, K: int) -> float:
    """t = (1/4) sqrt(K/B) of the hard instances in Theorem 5(iii) of the paper. The theorem needs
    K >= 4 and B >= K/4 (so that t <= 1/2); ValueError otherwise."""
    K = _check_K(K)
    if K < 4:
        raise ValueError("Theorem 5(iii) needs K >= 4")
    if not B >= K / 4:
        raise ValueError(f"Theorem 5(iii) needs B >= K/4 (got B={B}, K={K})")
    return float(0.25 * np.sqrt(K / B))


def lower_bound_excess(B, K: int, eps: float | None = None, expected: bool = False):
    """Theorem 5(iii): some instance has excess risk >= (sin eps / 8) sqrt(K/B) with probability >= 1/2;
    expected=True gives the implied bound (sin eps / 16) sqrt(K/B) on the worst expected excess risk.
    Needs K >= 4 and B >= K/4 for every budget given; ValueError otherwise."""
    K = _check_K(K)
    Bs = np.asarray(B, float)
    if K < 4 or not np.all(Bs >= K / 4):
        raise ValueError("Theorem 5(iii) needs K >= 4 and B >= K/4")
    eps = default_eps(K) if eps is None else eps
    c = 16 if expected else 8
    return np.sin(eps) / c * np.sqrt(K / Bs)
