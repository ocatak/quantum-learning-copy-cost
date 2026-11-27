"""Operators of the paper: Pauli strings, anticommuting sets, the families H_{m,G} (Definition 4) and
T_{K,eps} (Section 5.3), and qubit pairs (Proposition 4), as dense matrices (small dimensions only).

Also the explicit joint POVMs that the paper writes down: the block POVM of eq. (jointpovm), the
bisector / anti-bisector POVM of a qubit pair, and the kappa-cover measurement of the tilted family.
"""
from __future__ import annotations

import itertools
import math

import numpy as np

I2 = np.eye(2)
X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1.0, -1]).astype(complex)
PAULI = {"I": I2.astype(complex), "X": X, "Y": Y, "Z": Z}


def kron(*ops: np.ndarray) -> np.ndarray:
    out = np.array([[1.0]], complex)
    for o in ops:
        out = np.kron(out, o)
    return out


def pauli(label: str) -> np.ndarray:
    """Pauli string, e.g. 'XZ' -> X (x) Z."""
    try:
        return kron(*[PAULI[c] for c in label])
    except KeyError as e:
        raise ValueError(f"bad Pauli label {label!r}") from e


def commute(A: np.ndarray, B: np.ndarray, tol: float = 1e-9) -> bool:
    return bool(np.linalg.norm(A @ B - B @ A) < tol)


def is_commuting(A: list[np.ndarray], group) -> bool:
    """True if the observables A[k], k in group, pairwise commute."""
    return all(commute(A[i], A[j]) for i, j in itertools.combinations(group, 2))


def anticommuting_set(q: int) -> list[np.ndarray]:
    """2q+1 pairwise-anticommuting Pauli strings on q qubits (Jordan-Wigner Majoranas, then the parity)."""
    ops = []
    for j in range(q):
        ops.append(kron(*([Z] * j + [X] + [I2] * (q - j - 1))))
        ops.append(kron(*([Z] * j + [Y] + [I2] * (q - j - 1))))
    ops.append(kron(*([Z] * q)))
    return ops


# ------------------------------------------------------------------ H_{m,G}

def block_qubits(G: int) -> int:
    """Qubits per register of H_{m,G}: q = max{1, ceil((G-1)/2)} (Definition 4)."""
    return max(1, math.ceil((G - 1) / 2))


def block_family(m: int, G: int) -> list[np.ndarray]:
    """H_{m,G}: K = mG Pauli strings A_{j,i} = A[j*G + i] on m registers of q qubits; the G strings of
    a register pairwise anticommute, strings of different registers commute."""
    q = block_qubits(G)
    local = anticommuting_set(q)[:G]
    eye = np.eye(2 ** q)
    return [kron(*[loc if r == j else eye for r in range(m)]) for j in range(m) for loc in local]


def contexts(m: int, G: int) -> list[tuple[int, ...]]:
    """The G contexts {A_{1,i}, ..., A_{m,i}} of H_{m,G} (indices into ``block_family``)."""
    return [tuple(j * G + i for j in range(m)) for i in range(G)]


def blocks(m: int, G: int) -> list[tuple[int, ...]]:
    """The m anticommuting blocks {A_{j,1}, ..., A_{j,G}} of H_{m,G}."""
    return [tuple(j * G + i for i in range(G)) for j in range(m)]


def joint_povm(A: list[np.ndarray]) -> dict[tuple, np.ndarray]:
    """Eq. (jointpovm): F_b = 2^{-G} (I + sum_i b_i A_i / sqrt(G)) for G pairwise anticommuting A_i."""
    G, d = len(A), A[0].shape[0]
    return {b: (np.eye(d) + sum(bi * Ai for bi, Ai in zip(b, A)) / np.sqrt(G)) / 2 ** G
            for b in itertools.product([1, -1], repeat=G)}


def block_instance(A: list[np.ndarray], h: int, s: int, eps: float) -> np.ndarray:
    """rho_{h,s} = (I + s eps A_h)/d, the hard instance of Theorem 2."""
    d = A[0].shape[0]
    return (np.eye(d) + s * eps * A[h]) / d


# ------------------------------------------------------------------ qubit pairs

def dot_sigma(n: np.ndarray) -> np.ndarray:
    return n[0] * X + n[1] * Y + n[2] * Z


def pair_vectors(theta_deg: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bloch vectors (a, a', n1, n2): a = z axis, a' = (sin theta, 0, cos theta), n1 the bisector,
    n2 = (a - a')/|a - a'| the anti-bisector."""
    t = np.radians(theta_deg)
    a = np.array([0.0, 0.0, 1.0])
    ap = np.array([np.sin(t), 0.0, np.cos(t)])
    return a, ap, (a + ap) / np.linalg.norm(a + ap), (a - ap) / np.linalg.norm(a - ap)


def pair_observables(theta_deg: float) -> list[np.ndarray]:
    """A = a.sigma and A' = a'.sigma at angle theta."""
    a, ap, _, _ = pair_vectors(theta_deg)
    return [dot_sigma(a), dot_sigma(ap)]


def pair_threshold(theta_deg: float) -> float:
    """Proposition 4: eta* = 1/(cos(theta/2) + sin(theta/2))."""
    t = np.radians(theta_deg)
    return float(1 / (np.cos(t / 2) + np.sin(t / 2)))


def pair_joint_povm(theta_deg: float) -> dict[tuple, np.ndarray]:
    """Threshold joint POVM of a qubit pair (Section 4.1): with probability c/(c+s) measure n1 and report the
    outcome for both observables, with probability s/(c+s) measure n2 and report the outcome and its negation."""
    t = np.radians(theta_deg)
    c, s = np.cos(t / 2), np.sin(t / 2)
    _, _, n1, n2 = pair_vectors(theta_deg)
    proj = lambda n, sign: (I2 + sign * dot_sigma(n)) / 2
    return {(1, 1): c / (c + s) * proj(n1, 1), (-1, -1): c / (c + s) * proj(n1, -1),
            (1, -1): s / (c + s) * proj(n2, 1), (-1, 1): s / (c + s) * proj(n2, -1)}


def pair_instance(theta_deg: float, y: int, r: float) -> np.ndarray:
    """rho_y = (I + y r n2.sigma)/2, the selection instance of Section 6.2 (labels y = +-1)."""
    _, _, _, n2 = pair_vectors(theta_deg)
    return (I2 + y * r * dot_sigma(n2)) / 2


# ------------------------------------------------------------------ T_{K,eps}

def tilted_qubits(K: int) -> int:
    """N = ceil(K/2) qubits: K + 1 pairwise anticommuting strings need K + 1 <= 2N + 1."""
    return math.ceil(K / 2)


def tilted_strings(K: int) -> tuple[np.ndarray, list[np.ndarray]]:
    """(Z_0, [P_1, ..., P_K]): pairwise anticommuting Pauli strings on N = ceil(K/2) qubits
    (P_k the first K Majorana strings, Z_0 the parity Z^{(x)N})."""
    ops = anticommuting_set(tilted_qubits(K))
    return ops[-1], ops[:K]


def tilted_family(K: int, eps: float | None = None) -> list[np.ndarray]:
    """T_{K,eps}: A_k = cos(eps) Z_0 + sin(eps) P_k (default eps = 1/K, as in Section 6.3)."""
    eps = 1.0 / K if eps is None else eps
    Z0, P = tilted_strings(K)
    return [np.cos(eps) * Z0 + np.sin(eps) * Pk for Pk in P]


def tilted_instance(K: int, J: int, t: float) -> np.ndarray:
    """rho_J = (I + t P_J)/2^N, the hard instance D_J (label y = 1)."""
    _, P = tilted_strings(K)
    d = P[0].shape[0]
    return (np.eye(d) + t * P[J]) / d


def kappa_cover_params(K: int, eps: float | None = None) -> tuple[float, float]:
    """(eta, p) of Theorem 4(i): sharpness eta = 1/(cos eps + sqrt(K) sin eps) of every A_k under the
    kappa-cover measurement, and the probability p = eta cos eps of measuring Z_0."""
    if int(K) != K or K < 2:
        raise ValueError(f"the tilted family needs an integer K >= 2, got {K!r}")
    eps = 1.0 / K if eps is None else eps
    eta = 1.0 / (np.cos(eps) + np.sqrt(K) * np.sin(eps))
    return float(eta), float(eta * np.cos(eps))


def kappa_cover_povm(K: int, eps: float | None = None) -> dict[tuple, np.ndarray]:
    """Effects F_b, b in {+-1}^K, of the kappa-cover measurement: Z_0 with probability p (outcome reported for every
    k), otherwise the joint POVM of P_1, ..., P_K."""
    eta, p = kappa_cover_params(K, eps)
    Z0, P = tilted_strings(K)
    I = np.eye(Z0.shape[0])
    F = {}
    for b in itertools.product([1, -1], repeat=K):
        e = (1 - p) * (I + sum(bk * Pk for bk, Pk in zip(b, P)) / np.sqrt(K)) / 2 ** K
        if all(v == 1 for v in b):
            e = e + p * (I + Z0) / 2
        if all(v == -1 for v in b):
            e = e + p * (I - Z0) / 2
        F[b] = e
    return F
