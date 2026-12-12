"""simulations.py: closed forms, exact laws, and validation of the count-based shortcuts against the Born rule
on explicit operators (the checks that used to be stored as 'Born-rule checks' in the result files)."""
import math

import numpy as np
import pytest
from scipy import stats

from copycost import operators as op, simulations as sim

THETAS = [5.0, 20.0, 60.0, 90.0]


# ------------------------------------------------------------------ 6.1

def test_block_budget_grid_and_validation():
    B = sim.budget_grid()
    assert len(B) == 34 and B[0] == 60 and B[-1] == 250000
    with pytest.raises(ValueError):
        sim.success_nonadaptive(100, 4, "grouped", np.random.default_rng(0), K=90)
    with pytest.raises(ValueError):
        sim.success_nonadaptive(100, 3, "bogus", np.random.default_rng(0))


def test_block_success_orderings_and_exact_binomial():
    rng = np.random.default_rng(0)
    # G = 1: the three learners coincide in law; large budget -> 1, tiny budget -> chance
    assert sim.success_nonadaptive(100000, 3, "grouped", rng, T=200) == 1.0
    assert sim.success_nonadaptive(3, 3, "joint", rng, T=4000) < 0.1
    a = sim.success_nonadaptive(1500, 1, "oracle", rng, T=20000)
    b = sim.success_nonadaptive(1500, 1, "grouped", rng, T=20000)
    assert a == pytest.approx(b, abs=0.02)


def test_block_shortcut_vs_born_rule():
    """Count model (binomials) vs copy-by-copy Born-rule sampling from the joint POVM of every block, m = 2, G = 3,
    and vs sharp contexts. K = 6, eps = 0.3."""
    m, G, eps, B, T = 2, 3, 0.3, 90, 3000
    K = m * G
    A = op.block_family(m, G)
    rng = np.random.default_rng(11)
    rho = {s: op.block_instance(A, 0, s, eps) for s in (1, -1)}
    # joint: outcome b of the product POVM on 2 blocks, law prod_j Tr(F_b^{(j)} rho) -- sample all 2^K outcomes
    F1, F2 = op.joint_povm(A[:3]), op.joint_povm(A[3:])
    keys = [tuple(b1) + tuple(b2) for b1 in F1 for b2 in F2]
    effects = [F1[b[:3]] @ F2[b[3:]] for b in keys]      # the two blocks act on different registers and commute
    wins = 0
    for s in (1, -1):
        pr = np.clip([np.real(np.trace(e @ rho[s])) for e in effects], 0, None)
        pr /= pr.sum()
        idx = rng.choice(len(keys), size=(T // 2, B), p=pr)
        bm = np.array(keys, float)[idx]                         # (T/2, B, K)
        z = s * bm.sum(1) + 1e-9 * rng.random((T // 2, K))      # statistic y b_k (eta factor does not change argmax)
        wins += np.sum(z.argmax(1) == 0)
    p_born = wins / T
    p_cnt = sim.success_nonadaptive(B, G, "joint", np.random.default_rng(12), T=40000, K=K, eps=eps)
    assert p_born == pytest.approx(p_cnt, abs=4.5 * math.sqrt(p_cnt * (1 - p_cnt) * (1 / T + 1 / 40000)))


def test_seqhalving_is_worse_and_improves_with_budget():
    rng = np.random.default_rng(2)
    lo = sim.success_seqhalving(2000, 3, rng, T=2000)
    hi = sim.success_seqhalving(40000, 3, rng, T=2000)
    g = sim.success_nonadaptive(2000, 3, "grouped", rng, T=2000)
    assert hi > 0.99 and lo < g


def test_p_beats_nulls_exact():
    assert sim.p_beats_nulls(10, 0.3, 0) == 1.0
    p = (1 + 0.3) / 2                                     # n = 1, one null: win outright, or win a tie with a coin
    assert sim.p_beats_nulls(1, 0.3, 1) == pytest.approx(p * 0.5 + 0.5 * (p * 0.5 + (1 - p) * 0.5))
    assert sim.p_beats_nulls(50, 0.0, 9) == pytest.approx(0.1)          # no signal: symmetric
    n, eps, brute = 4, 0.4, 0.0                           # brute force with two nulls
    px = stats.binom.pmf(range(n + 1), n, (1 + eps) / 2)
    p0 = stats.binom.pmf(range(n + 1), n, 0.5)
    for x in range(n + 1):
        for a in range(n + 1):
            for b in range(n + 1):
                if x >= max(a, b):
                    brute += px[x] * p0[a] * p0[b] / (1 + (a == x) + (b == x))
    assert sim.p_beats_nulls(n, eps, 2) == pytest.approx(brute)
    rng = np.random.default_rng(4)                        # the cover learner of Fig. 1 with n copies per context
    exact = sim.p_beats_nulls(500, 0.1, 89)
    mc = sim.success_nonadaptive(1500, 3, "grouped", rng, T=40000)
    assert abs(exact - mc) < 4.5 * math.sqrt(exact * (1 - exact) / 40000)
    assert 0 <= sim.p_beats_nulls(4000, 0.1, 9 * 10 ** 6 - 1) <= 1
    with pytest.raises(ValueError):
        sim.p_beats_nulls(-1, 0.1, 3)


def test_b90_cover_exact():
    f = lambda n: sim.p_beats_nulls(n, sim.EPS_DEFAULT, sim.K_DEFAULT - 1)
    for G in (1, 3, 9):
        b = sim.b90_cover_exact(G)
        assert b % G == 0 and f(b // G) >= 0.9 > f(b // G - 1)
    assert sim.b90_cover_exact(1) == pytest.approx(1507, rel=0.03)      # Monte Carlo value of Section 6.1: 1507 G


def test_moss_winner_stats_and_blockselect():
    rng = np.random.default_rng(5)
    assert sim.moss_winner_stats(50, 1, rng) == {"uniform": 1.0, "last_half": 1.0, "most_played": 1.0}
    lo = sim.moss_winner_stats(200, 3, rng, T=500)
    hi = sim.moss_winner_stats(20000, 3, rng, T=500)
    for r in sim.RULES_BLOCK:
        assert 0 <= lo[r] <= 1 and hi[r] > lo[r]
    assert hi["most_played"] >= hi["last_half"] >= hi["uniform"]
    short = sim.moss_winner_stats(2, 5, rng, T=100)       # B1 < G: only arms 0 and 1 are played
    assert short["uniform"] == 0.5
    a = sim.success_blockselect(400, 3, rng, T=500)       # default rule: 'last_half', Algorithm 6 as stated
    b = sim.success_blockselect(40000, 3, rng, T=500)
    assert 0 < a < b < 1
    for bad in (dict(B=1, G=3), dict(B=100, G=4), dict(B=100, G=3, recommend="bogus")):
        with pytest.raises(ValueError):
            sim.success_blockselect(rng=rng, **bad)
    with pytest.raises(ValueError):
        sim.moss_winner_stats(0, 3, rng)


def test_bisect_b90_monotone_curve():
    f = lambda B, G: 1.0 if B >= 1234 else 0.0
    assert 1234 <= sim.bisect_b90(f, 0, lo=10, hi=1e6, rel=1.001) <= 1234 * 1.001 + 1


def test_b90_repeatability_structure():
    r = sim.b90_repeatability("grouped", G_values=(1, 2), reps=2, T=300, K=6, eps=0.3)
    assert np.array(r["b90"]).shape == (2, 2) and set(r) == {"b90", "slope_mean", "slope_sd"}


# ------------------------------------------------------------------ 6.2

@pytest.mark.parametrize("theta", THETAS)
def test_variance_closed_forms(theta):
    s, c = np.sin(np.radians(theta) / 2), np.cos(np.radians(theta) / 2)
    assert sim.per_copy_variance(theta, "ideal") == 2
    assert sim.per_copy_variance(theta, "grouped") == 4
    assert sim.per_copy_variance(theta, "joint") == pytest.approx(4 * s * (c + s))
    assert sim.per_copy_variance(theta, "contrast") == pytest.approx(4 * s ** 2)


def _pair_settings(theta):
    """(effects, values) per learner from explicit operators; values are attached before multiplying by y."""
    a, ap, n1, n2 = op.pair_vectors(theta)
    c, s = np.cos(np.radians(theta) / 2), np.sin(np.radians(theta) / 2)
    proj = lambda n: [(op.I2 + op.dot_sigma(n)) / 2, (op.I2 - op.dot_sigma(n)) / 2]
    E = op.pair_joint_povm(theta)
    eta = 1 / (c + s)
    keys = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    return {"ideal": [(proj(a), [1.0, -1.0]), (proj(ap), [1.0, -1.0])],
            "grouped": [(proj(a), [1.0, -1.0]), (proj(ap), [1.0, -1.0])],
            "joint": [([E[k] for k in keys], [(j - k) / eta for j, k in keys])],
            "contrast": [(proj(n2), [2 * s, -2 * s])]}


@pytest.mark.parametrize("theta,g", [(20.0, 0.0), (20.0, 0.3), (60.0, 0.0), (60.0, 0.3), (5.0, 0.02), (90.0, 0.3)])
def test_variance_exact_from_operators(theta, g):
    """Per-copy variances computed exactly from the measurement operators equal the closed forms."""
    r = 0.0 if g == 0 else sim.instance_r(theta, g)
    rho = {y: op.pair_instance(theta, y, r) for y in (1, -1)}

    def moments(effects, values):
        m1 = sum(0.5 * y * np.real(np.trace(E @ rho[y])) * v for y in (1, -1) for E, v in zip(effects, values))
        m2 = sum(0.5 * np.real(np.trace(E @ rho[y])) * v ** 2 for y in (1, -1) for E, v in zip(effects, values))
        return m1, m2
    for learner, st in _pair_settings(theta).items():
        if learner == "ideal":
            (a1, a2), (b1, b2) = moments(*st[0]), moments(*st[1])
            var = (a2 - a1 ** 2) + (b2 - b1 ** 2)
        elif learner == "grouped":
            (a1, a2), (b1, b2) = moments(*st[0]), moments(*st[1])
            var = 2 * (a2 - a1 ** 2) + 2 * (b2 - b1 ** 2)
        else:
            m1, m2 = moments(*st[0])
            var = m2 - m1 ** 2
        assert var == pytest.approx(sim.per_copy_variance(theta, learner, g), abs=1e-12), learner


def _p_born(B, theta, learner, g, rng, T):
    """Pr[select A] by copy-by-copy Born-rule sampling from the explicit operators."""
    r = sim.instance_r(theta, g)
    rho = {y: op.pair_instance(theta, y, r) for y in (1, -1)}
    st = _pair_settings(theta)[learner]
    y = np.where(rng.random((T, B)) < 0.5, 1, -1)

    def draw(effects, values):
        out = np.empty((T, B))
        u = rng.random((T, B))
        for yv in (1, -1):
            pr = np.array([np.real(np.trace(E @ rho[yv])) for E in effects])
            idx = np.minimum(np.searchsorted(np.cumsum(pr), u, side="right"), len(pr) - 1)
            out[y == yv] = np.asarray(values)[idx[y == yv]]
        return out * y
    if learner == "ideal":
        est = draw(*st[0]).mean(1) - draw(*st[1]).mean(1)
    elif learner == "grouped":
        za, zb = draw(*st[0])[:, 0::2], draw(*st[1])[:, 1::2]
        nA, nB = za.shape[1], zb.shape[1]
        est = za.sum(1) * nB - zb.sum(1) * nA if nB else za.sum(1)
    else:
        est = draw(*st[0]).sum(1)
    est = np.round(est, 9)
    coin = rng.random(T) < 0.5
    return float(np.mean((est > 0) | ((est == 0) & coin)))


@pytest.mark.parametrize("theta,g,B", [(20.0, 0.2, 40), (20.0, 0.2, 41), (60.0, 0.3, 25), (5.0, 0.02, 31)])
def test_exact_success_vs_count_mc_and_born(theta, g, B):
    rng = np.random.default_rng(B)
    T = 20000
    for learner in sim.LEARNERS_PAIR:
        pe = sim.p_correct_exact(B, theta, learner, g)
        se = np.sqrt(max(pe * (1 - pe), 1e-4) / T)
        assert sim.p_correct_mc(B, theta, learner, g, rng, T) == pytest.approx(pe, abs=4.5 * se)
        assert _p_born(B, theta, learner, g, rng, 4000) == pytest.approx(pe, abs=4.5 * np.sqrt(max(pe * (1 - pe), 1e-4) / 4000))


def test_grouped_even_budget_reduces_to_ideal():
    for B in (10, 200, 2000):
        assert sim.p_correct_exact(B, 30.0, "grouped", 0.05) == pytest.approx(
            sim.p_correct_exact(B // 2, 30.0, "ideal", 0.05), abs=1e-12)


def test_b90_exact_first_crossing_and_ordering():
    theta, g = 20.0, 0.02
    b = {L: sim.b90_exact(theta, L, g) for L in sim.LEARNERS_PAIR}
    for L, v in b.items():
        assert sim.p_correct_exact(v, theta, L, g) >= 0.9 > sim.p_correct_exact(v - 1, theta, L, g)
        z = stats.norm.ppf(0.9)
        assert v == pytest.approx(z ** 2 * sim.per_copy_variance(theta, L, g) / g ** 2, rel=0.03)
    assert b["contrast"] < b["joint"] < b["ideal"] < b["grouped"]
    assert b["grouped"] / b["ideal"] == pytest.approx(2, rel=0.01)


def test_joint_probs_and_instance():
    for theta in THETAS:
        r = sim.instance_r(theta, 0.02)
        P = sim.joint_probs(theta, r)
        assert P.sum() == pytest.approx(1)
        a, ap, n1, n2 = op.pair_vectors(theta)
        assert r * (a @ n2 - ap @ n2) == pytest.approx(0.02)
        # law of (yj, yk) from the explicit POVM on rho_y, label folded in
        E = op.pair_joint_povm(theta)
        pr = {k: 0.5 * sum(np.real(np.trace(E[(y * k[0], y * k[1])] @ op.pair_instance(theta, y, r))) for y in (1, -1))
              for k in E}
        assert [pr[(1, 1)], pr[(1, -1)], pr[(-1, 1)], pr[(-1, -1)]] == pytest.approx(list(P))


def test_common_component_numbers():
    """Section 6.2: mu_A = 0.81, mu_A' = 0.79 at 20 degrees: ratios 2.00, 1.12, 0.167; (c+s)/s = 6.67 (the paper prints 6.69, see test_reproduce)."""
    r = sim.instance_variance_ratios(20.0, 0.02, 0.8)
    assert (r["mu_A"], r["mu_Ap"]) == pytest.approx((0.81, 0.79))
    assert round(r["ratio_to_ideal"]["grouped"], 2) == 2.00
    assert round(r["ratio_to_ideal"]["joint"], 2) == 1.12
    assert round(r["ratio_to_ideal"]["contrast"], 3) == 0.167
    assert round(r["joint_over_contrast"], 2) == 6.67
    # on the paper's instance (common = 0) the same function gives the maximally-mixed-like ratios
    r0 = sim.instance_variance_ratios(20.0, 0.02, 0.0)
    assert r0["ratio_to_ideal"]["contrast"] == pytest.approx(0.0603, rel=0.01)   # B_0.9 ratio 0.0603, variance ratio 0.0601
    assert r0["ratio_to_ideal"]["joint"] == pytest.approx(0.402, rel=0.01)
    with pytest.raises(ValueError):
        sim.instance_variance_ratios(20.0, 0.02, 1.0)


def test_pair_validation():
    with pytest.raises(ValueError):
        sim.per_copy_variance(1.0, "contrast", 0.02)
    with pytest.raises(ValueError):
        sim.instance_r(0.0, 0.02)
    with pytest.raises(ValueError):
        sim.instance_r(20.0, -1)
    with pytest.raises(ValueError):
        sim.p_correct_exact(0, 20.0, "joint", 0.02)
    with pytest.raises(ValueError):
        sim.per_copy_variance(20.0, "bogus")


# ------------------------------------------------------------------ 6.3

def _success_grouped_exact(B, K, t, eps):
    s = np.arange(B // K + 1)
    n = B // K
    f0, F0 = stats.binom.pmf(s, n, 0.5), stats.binom.cdf(s, n, 0.5)
    F0m = np.concatenate([[0.0], F0[:-1]])
    fJ = stats.binom.pmf(s, n, (1 + t * np.sin(eps)) / 2)
    return float(np.sum(fJ * (F0 ** K - F0m ** K) / (K * f0)))


def test_grouped_counts_vs_exact():
    rng = np.random.default_rng(1)
    for K, B in ((4, 400), (6, 1200)):
        pe = _success_grouped_exact(B, K, 0.3, 1 / K)
        T = 40000
        assert sim.success(B, K, "grouped", rng, T=T) == pytest.approx(pe, abs=4.5 * np.sqrt(pe * (1 - pe) / T))


def _born_success(B, K, learner, rng, T, t=0.3):
    eps = 1 / K
    rho = op.tilted_instance(K, 0, t)
    Z0, P = op.tilted_strings(K)
    A = op.tilted_family(K, eps)
    d = rho.shape[0]
    I = np.eye(d)
    born = lambda E: float(np.real(np.trace(E @ rho)))
    tie = lambda S: (S + 1e-9 * rng.random(S.shape)).argmax(1) == 0
    if learner == "contrast":
        pplus = np.array([born((I + Pk) / 2) for Pk in P])
        k = rng.integers(0, K, size=(T, B))
        o = np.where(rng.random((T, B)) < pplus[k], 1, -1)
        S = np.stack([np.sum(o * (k == j), 1) for j in range(K)], 1)
        n = np.stack([np.sum(k == j, 1) for j in range(K)], 1)
        return float(np.mean(tie(np.where(n > 0, S / np.maximum(n, 1), 0.0))))
    if learner == "grouped":
        pplus = np.array([born((I + Ak) / 2) for Ak in A])
        k = np.take_along_axis(np.array([rng.permutation(K) for _ in range(T)]), np.tile(np.arange(B) % K, (T, 1)), 1)
        o = np.where(rng.random((T, B)) < pplus[k], 1, -1)
        est = np.zeros((T, K))
        for j in range(K):
            n = np.sum(k == j, 1)
            est[:, j] = np.where(n > 0, np.sum(o * (k == j), 1) / np.maximum(n, 1), 0.0)
        return float(np.mean(tie(est)))
    F = op.kappa_cover_povm(K, eps)
    keys = list(F)
    probs = np.clip([born(F[b]) for b in keys], 0, None)
    probs /= probs.sum()
    idx = rng.choice(len(keys), size=(T, B), p=probs)
    counts = np.stack([np.sum(idx == i, 1) for i in range(len(keys))], 1)
    eta, _ = op.kappa_cover_params(K, eps)
    return float(np.mean(tie(counts @ np.array(keys, float) / eta)))


@pytest.mark.parametrize("K", [4, 6])
@pytest.mark.parametrize("learner", sim.LEARNERS_TILTED)
def test_tilted_count_laws_vs_born_rule(K, learner):
    rng = np.random.default_rng(10 * K + len(learner))
    for B in (150, 600):
        T = 3000
        pb = _born_success(B, K, learner, rng, T)
        pm = sim.success(B, K, learner, rng, T=4 * T)
        se = np.sqrt(max(pm * (1 - pm), 1e-3) * (1 / T + 1 / (4 * T)))
        assert pb == pytest.approx(pm, abs=4.5 * se)


def test_tilted_learner_ordering_and_validation():
    rng = np.random.default_rng(2)
    s = {L: sim.success(3000, 8, L, rng, T=4000) for L in sim.LEARNERS_TILTED}
    assert s["contrast"] > s["joint"] > s["grouped"]
    with pytest.raises(ValueError):
        sim.success(100, 1, "contrast", rng, T=10)
    with pytest.raises(ValueError):
        sim.success(100, 4, "bogus", rng, T=10)
    with pytest.raises(ValueError):
        sim.success(100, 4, "contrast", rng, T=10, t=2)
    with pytest.raises(ValueError):
        sim.success(0, 4, "contrast", rng, T=10)


def test_mom_counts_vs_per_copy():
    """Algorithm 3's exact count law (correct_mom) vs per-copy sampling of (k, s)."""
    K, t, T, delta = 4, 0.3, 3000, 0.1
    rng = np.random.default_rng(7)
    m = sim.mom_blocks(K, delta)
    assert m == int(np.ceil(8 * np.log(K ** 2 / delta)))
    for B in (200, 600):
        n = B // m
        k = rng.integers(0, K, size=(T, m, n))
        s = np.where(rng.random((T, m, n)) < np.where(k == 0, (1 + t) / 2, 0.5), 1, -1)
        S = np.stack([np.sum(s * (k == j), -1) for j in range(K)], -1).astype(float)
        Zb = (S[..., :, None] - S[..., None, :]) * K * np.sin(1 / K) / (2 * n)
        score = np.median(Zb, axis=1).min(-1) + 1e-9 * rng.random((T, K))
        b = float(np.mean(score.argmax(1) == 0))
        a = sim.success_mom(B, K, rng, T=T, t=t)
        assert a == pytest.approx(b, abs=4.5 * np.sqrt(max(a * (1 - a), 1e-3) * 2 / T))
    with pytest.raises(ValueError):
        sim.success_mom(2 * m - 1, K, rng, T=10)


def test_lower_bound_success_at_most_quarter_plus_one_over_K():
    """Proof of Theorem 4(iii): at t = (1/4) sqrt(K/B) every learner has success <= 1/K + 1/4."""
    K = 8
    rng = np.random.default_rng(3)
    for B in (4, 50, 1000, 100000):
        t = 0.25 * np.sqrt(K / B)
        for L in sim.LEARNERS_TILTED:
            assert sim.success(B, K, L, rng, T=6000, t=t) <= 1 / K + 0.25 + 0.02
    assert sim.adaptive_lower_bound(1000, 8) == pytest.approx(np.sqrt(8 / 1000) / 16)
    with pytest.raises(ValueError):
        sim.adaptive_lower_bound(1, 16)
    with pytest.raises(ValueError):
        sim.adaptive_lower_bound(100, 3)
