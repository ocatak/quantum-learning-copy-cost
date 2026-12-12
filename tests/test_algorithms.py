"""Algorithms 1-5 (copycost.algorithms) against the paper's statements."""
import math

import numpy as np
import pytest

from copycost import algorithms as al, operators as op, simulations as sim


# ------------------------------------------------------------------ Algorithm 1

def test_kappa_xyz_is_three():
    cover = al.compute_cover([op.X, op.Y, op.Z])
    assert cover.kappa_w == pytest.approx(3, abs=1e-5)                     # kappa = G = 3
    assert cover.K == 3 and sum(cover.w.values()) == pytest.approx(cover.kappa_w)


@pytest.mark.parametrize("theta", [20.0, 60.0])
def test_kappa_qubit_pair(theta):
    A = op.pair_observables(theta)
    cover = al.compute_cover(A)
    assert cover.kappa_w == pytest.approx(1 + np.sin(np.radians(theta)), abs=1e-5)
    eta = op.pair_threshold(theta)
    assert cover.eta[(0, 1)] == pytest.approx(eta, abs=1e-5)
    # the returned joint POVM has the marginals (I + eta A_k)/2
    F = cover.F[(0, 1)]
    for k in range(2):
        marg = sum(e for b, e in F.items() if b[k] == 1)
        assert np.allclose(marg, (np.eye(2) + cover.eta[(0, 1)] * A[k]) / 2, atol=1e-5)


@pytest.mark.parametrize("G,q", [(2, 1), (3, 1), (4, 2), (5, 2)])
def test_joint_sharpness_anticommuting(G, q):
    eta, F = al.joint_sharpness_sdp(op.anticommuting_set(q)[:G])
    assert eta == pytest.approx(1 / np.sqrt(G), abs=1e-5)
    assert np.allclose(sum(F.values()), np.eye(2 ** q), atol=1e-6)


def test_cover_contexts_only_and_commuting_family():
    """Only contexts: fractional chromatic number of the conflict graph (here G = 3); commuting family: kappa = 1."""
    A = op.block_family(2, 3)
    c = al.compute_cover(A, groups=op.contexts(2, 3))
    assert c.kappa_w == pytest.approx(3) and all(v == 1.0 for v in c.eta.values())
    ZZ = [op.pauli("ZI"), op.pauli("IZ"), op.pauli("ZZ")]
    assert al.compute_cover(ZZ).kappa_w == pytest.approx(1)


def test_commuting_group_povm_is_product_form():
    A = [op.pauli("ZI"), op.pauli("IZ")]
    cover = al.compute_cover(A, groups=[(0, 1)])
    F = cover.F[(0, 1)]
    assert np.allclose(F[(1, -1)], np.diag([0, 1, 0, 0]))
    assert cover.eta[(0, 1)] == 1.0


def test_tilted_kappa_below_cover_bound():
    """Theorem 4(i): 1 <= kappa <= (cos eps + sqrt(K) sin eps)^2."""
    K = 4
    kap = al.compute_cover(op.tilted_family(K), groups=[(0, 1, 2, 3)] + [(k,) for k in range(K)]).kappa_w
    eps = 1 / K
    assert 1 <= kap <= (np.cos(eps) + np.sqrt(K) * np.sin(eps)) ** 2 + 1e-6


def test_compute_cover_validation():
    with pytest.raises(ValueError):
        al.compute_cover([op.X, op.Z], groups=[(0,)])                      # candidate 1 not covered
    with pytest.raises(ValueError):
        al.compute_cover([np.array([[0, 1], [0, 0]], complex)])
    with pytest.raises(ValueError):
        al.check_binary_observables([])
    with pytest.raises(ValueError):
        al.check_binary_observables([op.Z, np.eye(4)])
    with pytest.raises(ValueError):
        al.check_binary_observables([0 * op.Z])


def test_sdp_failure_raises(monkeypatch):
    import cvxpy as cp

    def failing(self, *a, **k):
        self._status = cp.SOLVER_ERROR
    monkeypatch.setattr(cp.Problem, "solve", failing)
    with pytest.raises(RuntimeError):
        al.joint_sharpness_sdp([op.X, op.Z])


# ------------------------------------------------------------------ sampling oracle

def test_observe_born_rule():
    rho = (np.eye(2) + 0.6 * op.Z) / 2
    dist = al.Distribution([rho], [1])
    E = al.effects_array([(np.eye(2) + op.Z) / 2, (np.eye(2) - op.Z) / 2])
    y, o = al.observe(dist, E, 200000, np.random.default_rng(0))
    assert np.all(y == 1)
    assert np.mean(o == 0) == pytest.approx(0.8, abs=0.005)
    with pytest.raises(ValueError):
        al.effects_array([np.eye(2), np.eye(2)])
    with pytest.raises(ValueError):
        al.Distribution([rho], [1, 1])
    assert dist.mu([op.Z])[0] == pytest.approx(0.6)


# ------------------------------------------------------------------ Algorithm 2

def _block_dist(m, G, eps, h=0):
    A = op.block_family(m, G)
    states = [op.block_instance(A, h, s, eps) for s in (1, -1)]
    return A, al.Distribution(states, [1, -1])


@pytest.mark.parametrize("learner,m,G,B", [("grouped", 2, 3, 60), ("joint", 2, 2, 40)])
def test_cover_learner_matches_simulation(learner, m, G, B):
    """Algorithm 2 (Born-rule sampling on explicit operators) vs the exact count simulation of Section 6.1."""
    eps, T = 0.3, 1500
    A, dist = _block_dist(m, G, eps)
    K = m * G
    groups = op.contexts(m, G) if learner == "grouped" else [tuple(range(K))]
    cover = al.compute_cover(A, groups=groups)
    if learner == "joint":
        assert cover.eta[groups[0]] == pytest.approx(1 / np.sqrt(G), abs=1e-5)
    rng = np.random.default_rng(5)
    p_alg = np.mean([al.cover_learner(B, cover, dist, rng) == 0 for _ in range(T)])
    p_sim = sim.success_nonadaptive(B, G, learner, np.random.default_rng(6), T=40000, K=K, eps=eps)
    se = math.sqrt(p_sim * (1 - p_sim) / T + p_sim * (1 - p_sim) / 40000)
    assert abs(p_alg - p_sim) < 4.5 * se
    assert 0.2 < p_sim < 0.95                      # the comparison is informative


def test_cover_learner_budget_and_theorem1():
    """Theorem 1: Ex <= 2 sqrt(kappa_w log(2K/delta)/B) with probability >= 1 - delta."""
    m, G, eps = 2, 3, 0.3
    A, dist = _block_dist(m, G, eps)
    cover = al.compute_cover(A, groups=op.contexts(m, G))
    mu = dist.mu(A)
    B, delta, T = 300, 0.1, 400
    bound = 2 * math.sqrt(cover.kappa_w * math.log(2 * len(A) / delta) / B)
    rng = np.random.default_rng(2)
    ex = [al.excess_risk(mu, al.cover_learner(B, cover, dist, rng)) for _ in range(T)]
    assert np.mean(np.array(ex) <= bound) >= 1 - delta
    assert B >= cover.kappa_w / min(cover.w.values())
    big = [al.cover_learner(3000, cover, dist, rng) for _ in range(100)]
    assert np.mean(np.array(big) == 0) > 0.95


# ------------------------------------------------------------------ Algorithm 3

def _tilted_setup(K, t=0.3):
    A = op.tilted_family(K)
    _, P = op.tilted_strings(K)
    dist = al.Distribution([op.tilted_instance(K, 0, t)], [1])
    return A, P, dist, dist.mu(A)


def test_random_pauli_scheme():
    K, eps = 4, 0.25
    A, P, dist, mu = _tilted_setup(K)
    E, f = al.random_pauli_scheme(P, eps)
    assert np.allclose(E.sum(0), np.eye(E.shape[1]))
    for i in range(K):
        for j in range(i + 1, K):
            D = np.einsum("o,oab->ab", f[i, j], E)
            assert np.allclose(D, np.sin(eps) * (P[i] - P[j]) / 2)
            assert np.allclose(D, (A[i] - A[j]) / 2)
    assert al.scheme_cost(E, f) == pytest.approx(K / 2 * np.sin(eps) ** 2)    # c_E of Theorem 4(ii)


def test_contrast_learner_tilted_k4():
    K, t, delta = 4, 0.3, 0.1
    A, P, dist, mu = _tilted_setup(K, t)
    E, f = al.random_pauli_scheme(P, 1 / K)
    cE = al.scheme_cost(E, f)
    rng = np.random.default_rng(3)
    B, T = 4000, 150
    sel = np.array([al.contrast_learner(B, delta, E, f, dist, rng) for _ in range(T)])
    assert np.mean(sel == 0) >= 0.9                                           # best candidate w.h.p. (B_0.9 ~ 727)
    ex = np.array([al.excess_risk(mu, k) for k in sel])
    bound = min(max(np.linalg.norm((A[i] - A[j]) / 2, 2) for i in range(K) for j in range(K)),
                24 * math.sqrt(cE * math.log(K / delta) / B))
    assert np.mean(ex <= bound) >= 1 - delta                                  # Lemma 3
    # small budget: success is clearly lower (the test has power)
    small = np.mean([al.contrast_learner(2 * math.ceil(8 * math.log(K ** 2 / delta)), delta, E, f, dist, rng) == 0
                     for _ in range(T)])
    assert small < 0.7


def test_contrast_learner_matches_simulation():
    """Algorithm 3 on explicit operators vs correct_mom (exact count laws), K = 4, t = 0.3."""
    K, t, B, T = 4, 0.3, 700, 400
    A, P, dist, _ = _tilted_setup(K, t)
    E, f = al.random_pauli_scheme(P, 1 / K)
    rng = np.random.default_rng(4)
    pa = np.mean([al.contrast_learner(B, 0.1, E, f, dist, rng) == 0 for _ in range(T)])
    ps = sim.success_mom(B, K, np.random.default_rng(5), T=20000, t=t)
    assert abs(pa - ps) < 4.5 * math.sqrt(ps * (1 - ps) * (1 / T + 1 / 20000))
    assert 0.3 < ps < 0.97


def test_contrast_learner_needs_budget():
    A, P, dist, _ = _tilted_setup(4)
    E, f = al.random_pauli_scheme(P, 0.25)
    with pytest.raises(ValueError):
        al.contrast_learner(10, 0.1, E, f, dist, np.random.default_rng(0))


# ------------------------------------------------------------------ Algorithm 4

@pytest.mark.parametrize("theta", [20.0, 60.0])
def test_contrast_test_qubit_pair(theta):
    s = np.sin(np.radians(theta) / 2)
    A = op.pair_observables(theta)
    D = (A[0] - A[1]) / 2
    assert np.linalg.eigvalsh(D) == pytest.approx([-s, s])
    g = 0.4 * 2 * s                                  # r = 0.4
    r = g / (2 * s)
    dist = al.Distribution([op.pair_instance(theta, y, r) for y in (1, -1)], [1, -1])
    assert dist.mu(A)[0] - dist.mu(A)[1] == pytest.approx(g)
    rng = np.random.default_rng(1)
    delta, T = 0.1, 400
    # large budget: selects candidate 1 (A) w.h.p.; exact law agrees with the simulation
    assert np.mean([al.contrast_test(800, D, dist, rng) == 1 for _ in range(T)]) > 0.98
    B = 12
    pa = np.mean([al.contrast_test(B, D, dist, rng) == 1 for _ in range(4000)])
    pe = sim.p_correct_exact(B, theta, "contrast", g)
    assert pa == pytest.approx(pe, abs=4.5 * math.sqrt(pe * (1 - pe) / 4000))
    # Theorem 3(i): Ex <= ||D|| sqrt(2 log(1/delta)/B) with probability >= 1 - delta
    B = 60
    bound = s * math.sqrt(2 * math.log(1 / delta) / B)
    sel = np.array([al.contrast_test(B, D, dist, rng) for _ in range(T)])
    ex = np.where(sel == 1, 0.0, g / 2)
    assert np.mean(ex <= bound) >= 1 - delta


def test_contrast_test_zero_sum_coin():
    D = op.Z
    dist = al.Distribution([np.eye(2) / 2], [1])
    out = [al.contrast_test(1, D, dist, np.random.default_rng(i)) for i in range(400)]
    assert set(out) <= {1, 2}
    assert 0.35 < np.mean(np.array(out) == 1) < 0.65


# ------------------------------------------------------------------ Algorithm 5

def test_bandit_select_tilted():
    K, t = 4, 0.5
    A, P, dist, mu = _tilted_setup(K, t)
    # hidden index J = 2 so that low-index tie breaking cannot help
    dist = al.Distribution([op.tilted_instance(K, 2, t)], [1])
    mu = dist.mu(A)
    eps = 1 / K
    assert mu[2] == pytest.approx(t * np.sin(eps))
    rng = np.random.default_rng(8)
    T = 60
    mean_ex = []
    for B in (8, 300, 3000):
        ex = [al.excess_risk(mu, al.bandit_select(B, P, dist, rng)) for _ in range(T)]
        mean_ex.append(np.mean(ex))
    assert mean_ex[0] > mean_ex[1] > mean_ex[2] - 1e-12 or mean_ex[0] > mean_ex[2]
    assert mean_ex[2] < 0.6 * mean_ex[0]
    for B, e in zip((8, 300, 3000), mean_ex):
        assert e <= 49 * np.sin(eps) * math.sqrt(K / B)                       # Remark 1
    with pytest.raises(ValueError):
        al.bandit_select(2, P, dist, rng)


# ------------------------------------------------------------------ Algorithm 6

def test_commuting_joint_povm_marginals():
    A = op.block_family(3, 2)
    obs = [A[0], A[3], A[4]]                              # one candidate per block
    E, b = al.commuting_joint_povm(obs)
    assert E.shape == (8, 8, 8) and b.shape == (8, 3)
    rng = np.random.default_rng(3)
    v = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    rho = v @ v.conj().T
    rho /= np.trace(rho).real
    p = al.born_probs(E, [rho])[0]
    for j, Aj in enumerate(obs):                          # each outcome has the law of its own sharp measurement
        assert p @ b[:, j] == pytest.approx(np.real(np.trace(Aj @ rho)))
    with pytest.raises(ValueError):
        al.commuting_joint_povm([A[0], A[1]])             # two candidates of one block anticommute


@pytest.mark.parametrize("winner", ["uniform", "last_half", "most_played"])
def test_block_select_matches_simulation(winner):
    """Algorithm 6 (Born-rule sampling on explicit operators) vs the simulation of Section 6.1, hidden index 0."""
    m, G, eps, B, T = 2, 2, 0.5, 60, 600
    A, dist = _block_dist(m, G, eps)
    rng = np.random.default_rng(21)
    p_alg = np.mean([al.block_select(B, A, m, G, dist, rng, winner=winner) == 0 for _ in range(T)])
    p_sim = sim.success_blockselect(B, G, np.random.default_rng(22), T=40000, K=m * G, eps=eps, recommend=winner)
    se = math.sqrt(p_sim * (1 - p_sim) / T + p_sim * (1 - p_sim) / 40000)
    assert abs(p_alg - p_sim) < 4.5 * se
    assert 0.2 < p_sim < 0.97                             # the comparison is informative


def test_block_select_bound_and_validation():
    m, G, eps, h = 3, 2, 0.6, 3                           # hidden index in block 1, arm 1
    A, dist = _block_dist(m, G, eps, h=h)
    mu = dist.mu(A)
    assert mu[h] == pytest.approx(eps) and np.abs(np.delete(mu, h)).max() < 1e-12
    rng = np.random.default_rng(9)
    mean_ex = []
    for B in (2, 3, 60, 1500):                            # B1 < G for B = 2
        ex = [al.excess_risk(mu, al.block_select(B, A, m, G, dist, rng)) for _ in range(40)]
        mean_ex.append(np.mean(ex))
        assert mean_ex[-1] <= 139 * math.sqrt(G / B) + 3 * math.sqrt(math.log(2 * m) / B)  # Proposition 4(iii)
    assert mean_ex[-1] < 0.25 * mean_ex[0]
    with pytest.raises(ValueError):
        al.block_select(1, A, m, G, dist, rng)
    with pytest.raises(ValueError):
        al.block_select(10, A[:-1], m, G, dist, rng)
    with pytest.raises(ValueError):
        al.block_select(10, A, m, G, dist, rng, winner="bogus")
