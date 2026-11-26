"""E2: tilted family A_k = cos(eps) Z_0 + sin(eps) P_k (copycost.tilted)."""
import numpy as np
import pytest

from copycost import tilted as tl


@pytest.mark.parametrize("K", [4, 6])
def test_family_operators(K):
    Z0, P = tl.operators(K)
    ops = [Z0] + P
    d = Z0.shape[0]
    assert d == 2 ** tl.n_qubits(K)
    for i, a in enumerate(ops):
        for j, b in enumerate(ops):
            assert np.allclose(a @ b + b @ a, 2 * np.eye(d) * (i == j))
    for A in tl.candidates(K):
        assert np.allclose(A @ A, np.eye(d))
    rho = tl.instance(K, 2, 0.3)
    mu = [np.real(np.trace(A @ rho)) for A in tl.candidates(K)]
    assert np.allclose(mu, 0.3 * np.sin(1 / K) * (np.arange(K) == 2))


@pytest.mark.parametrize("K", [4, 6])
def test_kappa_cover_sharpness(K):
    """The kappa-cover measurement is a POVM and every A_k has sharpness 1/(cos eps + sqrt(K) sin eps)."""
    eps = 1 / K
    eta, p = tl.kappa_cover_params(K)
    assert eta == pytest.approx(1 / (np.cos(eps) + np.sqrt(K) * np.sin(eps)), abs=1e-15)
    F = tl.kappa_cover_povm(K)
    d = 2 ** tl.n_qubits(K)
    assert min(np.linalg.eigvalsh(e).min() for e in F.values()) > -1e-12
    assert np.allclose(sum(F.values()), np.eye(d), atol=1e-12)
    for k, A in enumerate(tl.candidates(K)):
        marg = sum(e for b, e in F.items() if b[k] == 1)
        assert np.allclose(marg, (np.eye(d) + eta * A) / 2, atol=1e-12)


def test_kappa_cover_not_above_sdp_threshold():
    """The construction is feasible, so its sharpness is at most the SDP threshold eta*(A_1..A_K)."""
    pytest.importorskip("cvxpy")
    from copycost.sdp import eta_star
    for K in (2, 4):
        assert tl.kappa_cover_params(K)[0] <= eta_star(tl.candidates(K)) + 1e-7


def test_p3_kl_inequality_random_povms():
    """Theorem 5(iii) proof: sum_J KL(q_0 || q_J) <= 2 t^2 for every POVM (N = 3 qubits, K = 6, t <= 1/2)."""
    K = 6
    _, P = tl.operators(K)
    d = P[0].shape[0]
    rng = np.random.default_rng(0)
    worst = 0.0
    for t in (0.05, 0.2, 0.5):
        for _ in range(150):
            rank = int(rng.integers(1, d + 1))
            n_out = int(rng.integers(-(-d // rank), 20))
            E = tl.random_povm(d, max(n_out, 2), rng, rank=rank)
            assert np.allclose(sum(E), np.eye(d), atol=1e-10)
            worst = max(worst, tl.kl_sum(E, P, t) / (2 * t ** 2))
        for _ in range(20):                                 # eigenbases of random combinations of the P_J
            c = rng.normal(size=K)
            worst = max(worst, tl.kl_sum(tl.eigenbasis_povm(sum(ci * Pi for ci, Pi in zip(c, P))), P, t) / (2 * t ** 2))
    assert worst <= 1.0


def test_lower_bound_constants():
    K, B = 8, 1000
    t = tl.lower_bound_t(B, K)
    assert t == pytest.approx(0.25 * np.sqrt(K / B))
    assert tl.lower_bound_excess(B, K) == pytest.approx(t * np.sin(1 / K) / 2)
    assert tl.lower_bound_excess(B, K, expected=True) == pytest.approx(t * np.sin(1 / K) / 4)


def test_grouped_counts_vs_exact():
    rng = np.random.default_rng(1)
    for K, B in ((4, 400), (6, 1200)):
        pe = tl.success_grouped_exact(B, K)
        T = 40000
        assert tl.success(B, K, "grouped", rng, T=T) == pytest.approx(pe, abs=4.5 * np.sqrt(pe * (1 - pe) / T))


@pytest.mark.parametrize("K", [4, 6])
@pytest.mark.parametrize("learner", tl.LEARNERS)
def test_count_laws_vs_born_rule(K, learner):
    """Count-based sampling against copy-by-copy Born-rule sampling from the explicit operators."""
    rng = np.random.default_rng(10 * K + len(learner))
    for B in (150, 600):
        T = 3000
        pb = tl.success_born(B, K, learner, rng, T=T)
        pm = tl.success(B, K, learner, rng, T=4 * T)
        se = np.sqrt(max(pm * (1 - pm), 1e-3) * (1 / T + 1 / (4 * T)))
        assert pb == pytest.approx(pm, abs=4.5 * se)


def test_learner_ordering():
    rng = np.random.default_rng(2)
    K, B = 8, 3000
    s = {L: tl.success(B, K, L, rng, T=4000) for L in tl.LEARNERS}
    assert s["contrast"] > s["joint"] > s["grouped"]


def _mom_per_copy(B, K, rng, T, t, delta=0.1):
    """Algorithm 5 simulated copy by copy (k uniform, s from the Born rule on rho_J), for comparison."""
    eps = 1 / K
    m = tl.mom_blocks(K, delta)
    n = B // m
    k = rng.integers(0, K, size=(T, m, n))
    s = np.where(rng.random((T, m, n)) < np.where(k == 0, (1 + t) / 2, 0.5), 1, -1)
    S = np.stack([np.sum(s * (k == j), -1) for j in range(K)], -1).astype(float)    # (T, m, K)
    Zb = (S[..., :, None] - S[..., None, :]) * K * np.sin(eps) / n
    score = np.median(Zb, axis=1).min(-1) + 1e-9 * rng.random((T, K))
    return float(np.mean(score.argmax(1) == 0))


def test_algorithm5_counts_vs_per_copy():
    rng = np.random.default_rng(7)
    K, t, T = 4, 0.3, 3000
    for B in (200, 600):
        a = tl.success_mom(B, K, rng, T=T, t=t)
        b = _mom_per_copy(B, K, rng, T, t)
        se = np.sqrt(max(a * (1 - a), 1e-3) * 2 / T)
        assert a == pytest.approx(b, abs=4.5 * se)


def test_algorithm5_blocks_and_budget():
    assert tl.mom_blocks(4, 0.1) == int(np.ceil(8 * np.log(160)))
    with pytest.raises(ValueError):
        tl.success_mom(2 * tl.mom_blocks(4, 0.1) - 1, 4, np.random.default_rng(0), T=10)
    with pytest.raises(ValueError):
        tl.success(100, 1, "contrast", np.random.default_rng(0), T=10)
    with pytest.raises(ValueError):
        tl.lower_bound_t(1, 16)
