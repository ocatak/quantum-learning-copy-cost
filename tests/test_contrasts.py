"""E1: selection between two qubit observables via their contrast (copycost.contrasts)."""
import numpy as np
import pytest

from copycost import contrasts as C

THETAS = [5.0, 20.0, 60.0, 90.0]


@pytest.mark.parametrize("theta", THETAS)
def test_variance_closed_forms(theta):
    s, c = np.sin(np.radians(theta) / 2), np.cos(np.radians(theta) / 2)
    assert C.per_copy_variance(theta, "ideal") == 2
    assert C.per_copy_variance(theta, "grouped") == 4
    assert C.per_copy_variance(theta, "joint") == pytest.approx(4 * s * (c + s))
    assert C.per_copy_variance(theta, "contrast") == pytest.approx(4 * s ** 2)


def test_instance_gap():
    """rho_y = (I + y r n2.sigma)/2 with r = g/(2s) has mu_A - mu_A' = g."""
    for theta in THETAS:
        a, ap, n2 = C.pair_vectors(theta)
        r = C.instance_r(theta, 0.02)
        assert r * (a @ n2 - ap @ n2) == pytest.approx(0.02)
        assert np.linalg.norm(a - ap) == pytest.approx(2 * np.sin(np.radians(theta) / 2))
    with pytest.raises(ValueError):
        C.instance_r(0.5, 0.02)


@pytest.mark.parametrize("theta", [20.0, 60.0])
@pytest.mark.parametrize("g", [0.0, 0.3])
def test_variance_vs_born_rule_monte_carlo(theta, g):
    """Exact per-copy variances against copy-by-copy sampling from the measurement operators."""
    rng = np.random.default_rng(int(theta) + int(10 * g))
    n = 400_000
    a, ap, n2 = C.pair_vectors(theta)
    from jointpovm.axes import I2, dot_sigma
    r = 0.0 if g == 0 else C.instance_r(theta, g)
    rho = {yv: (I2 + yv * r * dot_sigma(n2)) / 2 for yv in (1, -1)}
    for learner in C.LEARNERS:
        settings = C._effects(theta, learner)
        y = np.where(rng.random(n) < 0.5, 1, -1)
        z = []
        for effects, values in settings:
            out = np.empty(n)
            u = rng.random(n)
            for yv in (1, -1):
                pr = np.array([np.real(np.trace(E @ rho[yv])) for E in effects])
                idx = np.minimum(np.searchsorted(np.cumsum(pr), u, side="right"), len(pr) - 1)
                out[y == yv] = np.asarray(values)[idx[y == yv]]
            z.append(out * y)
        if learner == "ideal":
            stat = z[0] - z[1]
        elif learner == "grouped":           # one copy of the 1:1 split: 2 z_A or -2 z_A', each with probability 1/2
            half = rng.random(n) < 0.5
            stat = np.where(half, 2 * z[0], -2 * z[1])
        else:
            stat = z[0]
        assert stat.mean() == pytest.approx(g, abs=5 * stat.std() / np.sqrt(n))
        v = C.per_copy_variance(theta, learner, g)
        se = np.sqrt(np.mean((stat - stat.mean()) ** 4) - stat.var() ** 2) / np.sqrt(n)
        assert stat.var() == pytest.approx(v, abs=5 * se + 1e-12), learner


@pytest.mark.parametrize("theta,g,B", [(20.0, 0.2, 40), (20.0, 0.2, 41), (60.0, 0.3, 25), (5.0, 0.02, 31)])
def test_exact_success_vs_count_and_born_sampling(theta, g, B):
    rng = np.random.default_rng(B)
    T = 20000
    for learner in C.LEARNERS:
        pe = C.p_correct_exact(B, theta, learner, g)
        se = np.sqrt(max(pe * (1 - pe), 1e-4) / T)
        assert C.p_correct_mc(B, theta, learner, g, rng, T) == pytest.approx(pe, abs=4.5 * se)
        assert C.p_correct_born(B, theta, learner, g, rng, T) == pytest.approx(pe, abs=4.5 * se)


def test_grouped_even_budget_reduces_to_binomial():
    """For even B the grouped learner has the law of the ideal learner with B/2 copies."""
    for B in (10, 200, 2000):
        assert C.p_correct_exact(B, 30.0, "grouped", 0.05) == pytest.approx(
            C.p_correct_exact(B // 2, 30.0, "ideal", 0.05), abs=1e-12)


def test_b90_exact_is_first_crossing_and_ordering():
    theta, g = 20.0, 0.02
    b = {L: C.b90_exact(theta, L, g) for L in C.LEARNERS}
    for L, v in b.items():
        assert C.p_correct_exact(v, theta, L, g) >= 0.9 > C.p_correct_exact(v - 1, theta, L, g)
        assert v == pytest.approx(C.b90_normal(theta, L, g), rel=0.03)
    assert b["contrast"] < b["joint"] < b["ideal"] < b["grouped"]
    assert b["grouped"] / b["ideal"] == pytest.approx(2, rel=0.01)


@pytest.mark.parametrize("theta", [5.0, 20.0, 45.0, 60.0, 90.0])
@pytest.mark.parametrize("g", [0.0, 0.02, 0.3])
def test_variance_exact_from_operators(theta, g):
    """Per-copy variances computed exactly from the measurement operators equal the closed forms."""
    from jointpovm.axes import I2, dot_sigma
    if g > 2 * np.sin(np.radians(theta) / 2):
        pytest.skip("instance does not exist (r > 1)")
    r = 0.0 if g == 0 else C.instance_r(theta, g)
    _, _, n2 = C.pair_vectors(theta)
    rho = {yv: (I2 + yv * r * dot_sigma(n2)) / 2 for yv in (1, -1)}

    def moments(effects, values):          # E[y v], E[v^2] with y uniform
        m1 = sum(0.5 * yv * np.real(np.trace(E @ rho[yv])) * v for yv in (1, -1) for E, v in zip(effects, values))
        m2 = sum(0.5 * np.real(np.trace(E @ rho[yv])) * v ** 2 for yv in (1, -1) for E, v in zip(effects, values))
        return m1, m2
    for learner in C.LEARNERS:
        st = C._effects(theta, learner)
        if learner == "ideal":
            (a1, a2), (b1, b2) = moments(*st[0]), moments(*st[1])
            var = (a2 - a1 ** 2) + (b2 - b1 ** 2)
        elif learner == "grouped":        # 1:1 split: per copy 2 z_A or -2 z_A'
            (a1, a2), (b1, b2) = moments(*st[0]), moments(*st[1])
            var = 2 * (a2 - a1 ** 2) + 2 * (b2 - b1 ** 2)
        else:
            m1, m2 = moments(*st[0])
            var = m2 - m1 ** 2
        expect = C.per_copy_variance(theta, learner, g)
        assert var == pytest.approx(expect, abs=1e-12), learner


def test_input_validation():
    with pytest.raises(ValueError):
        C.per_copy_variance(1.0, "contrast", 0.02)        # r > 1: instance does not exist
    with pytest.raises(ValueError):
        C.instance_r(0.0, 0.02)
    with pytest.raises(ValueError):
        C.b90_normal(20.0, "joint", 0.0)
    with pytest.raises(ValueError):
        C.p_correct_exact(0, 20.0, "joint", 0.02)
