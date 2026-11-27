"""operators.py: Pauli strings, anticommuting sets, H_{m,G}, qubit pairs, T_{K,eps} and their explicit POVMs."""
import numpy as np
import pytest

from copycost import operators as op


def _acomm(a, b):
    return a @ b + b @ a


@pytest.mark.parametrize("q", [1, 2, 3, 4])
def test_anticommuting_set(q):
    A = op.anticommuting_set(q)
    d = 2 ** q
    assert len(A) == 2 * q + 1
    for i, a in enumerate(A):
        assert np.allclose(a @ a, np.eye(d))
        for j, b in enumerate(A):
            if i != j:
                assert np.allclose(_acomm(a, b), 0)


def test_pauli_and_commute():
    assert np.allclose(op.pauli("XZ"), np.kron(op.X, op.Z))
    assert op.commute(op.pauli("XX"), op.pauli("ZZ"))
    assert not op.commute(op.X, op.Z)
    assert op.is_commuting([op.pauli("XX"), op.pauli("ZZ"), op.pauli("YY")], (0, 1, 2))
    with pytest.raises(ValueError):
        op.pauli("XA")


@pytest.mark.parametrize("m,G", [(2, 3), (3, 2), (2, 5), (2, 1)])
def test_block_family(m, G):
    A = op.block_family(m, G)
    assert len(A) == m * G
    d = 2 ** (m * op.block_qubits(G))
    for k, a in enumerate(A):
        assert a.shape == (d, d) and np.allclose(a @ a, np.eye(d))
        assert abs(np.trace(a)) < 1e-12
    for blk in op.blocks(m, G):
        for i in blk:
            for j in blk:
                if i != j:
                    assert np.allclose(_acomm(A[i], A[j]), 0)
    for ctx in op.contexts(m, G):
        assert op.is_commuting(A, ctx)
    assert op.block_qubits(3) == 1 and op.block_qubits(5) == 2 and op.block_qubits(1) == 1
    # strings of different blocks commute
    assert op.commute(A[0], A[G])


@pytest.mark.parametrize("G,q", [(2, 1), (3, 1), (4, 2), (5, 2), (7, 3)])
def test_block_joint_povm(G, q):
    """eq. (jointpovm): a POVM with marginals (I + A_i/sqrt(G))/2; and sum_i <A_i>^2 <= 1 (Lemma 1)."""
    A = op.anticommuting_set(q)[:G]
    d = 2 ** q
    F = op.joint_povm(A)
    assert min(np.linalg.eigvalsh(e).min() for e in F.values()) > -1e-12
    assert np.allclose(sum(F.values()), np.eye(d))
    for i in range(G):
        marg = sum(e for b, e in F.items() if b[i] == 1)
        assert np.allclose(marg, (np.eye(d) + A[i] / np.sqrt(G)) / 2)
    rng = np.random.default_rng(1)
    for _ in range(300):
        v = rng.normal(size=d) + 1j * rng.normal(size=d)
        v /= np.linalg.norm(v)
        assert sum(np.real(v.conj() @ a @ v) ** 2 for a in A) <= 1 + 1e-12


def test_block_instance_born_rule():
    """Tr(F_b rho_{h,s}) = 2^-G (1 + s eps b_h / sqrt(G)): the law used by the block simulation."""
    G, eps = 3, 0.3
    A = op.anticommuting_set(1)[:G]
    F = op.joint_povm(A)
    for s in (1, -1):
        rho = op.block_instance(A, 0, s, eps)
        for b, e in F.items():
            assert np.real(np.trace(e @ rho)) == pytest.approx(2 ** -G * (1 + s * eps * b[0] / np.sqrt(G)))


@pytest.mark.parametrize("theta", [5, 20, 60, 90])
def test_pair_threshold_povm(theta):
    """The bisector / anti-bisector POVM is a POVM with marginals (I + eta A)/2 at eta = 1/(c+s)."""
    A = op.pair_observables(theta)
    E = op.pair_joint_povm(theta)
    eta = op.pair_threshold(theta)
    assert np.allclose(sum(E.values()), np.eye(2))
    assert min(np.linalg.eigvalsh(e).min() for e in E.values()) > -1e-12
    for k in range(2):
        marg = sum(e for b, e in E.items() if b[k] == 1)
        assert np.allclose(marg, (np.eye(2) + eta * A[k]) / 2)
    a, ap, n1, n2 = op.pair_vectors(theta)
    assert np.linalg.norm(a - ap) == pytest.approx(2 * np.sin(np.radians(theta) / 2))
    assert n1 @ n2 == pytest.approx(0, abs=1e-12)


@pytest.mark.parametrize("K", [2, 4, 6])
def test_tilted_family(K):
    Z0, P = op.tilted_strings(K)
    d = Z0.shape[0]
    assert d == 2 ** op.tilted_qubits(K)
    ops = [Z0] + P
    for i, a in enumerate(ops):
        for j, b in enumerate(ops):
            if i != j:
                assert np.allclose(_acomm(a, b), 0)
    A = op.tilted_family(K)
    for a in A:
        assert np.allclose(a @ a, np.eye(d))
    rho = op.tilted_instance(K, 1, 0.3)
    mu = [np.real(np.trace(a @ rho)) for a in A]
    assert np.allclose(mu, 0.3 * np.sin(1 / K) * (np.arange(K) == 1))


@pytest.mark.parametrize("K", [2, 4, 6])
def test_kappa_cover_povm(K):
    eps = 1 / K
    eta, p = op.kappa_cover_params(K)
    assert eta == pytest.approx(1 / (np.cos(eps) + np.sqrt(K) * np.sin(eps)), abs=1e-15)
    assert p == pytest.approx(eta * np.cos(eps))
    F = op.kappa_cover_povm(K)
    d = 2 ** op.tilted_qubits(K)
    assert min(np.linalg.eigvalsh(e).min() for e in F.values()) > -1e-12
    assert np.allclose(sum(F.values()), np.eye(d))
    for k, a in enumerate(op.tilted_family(K)):
        assert np.allclose(sum(e for b, e in F.items() if b[k] == 1), (np.eye(d) + eta * a) / 2)
    with pytest.raises(ValueError):
        op.kappa_cover_params(1)
