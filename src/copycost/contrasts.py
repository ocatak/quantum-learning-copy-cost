"""Selection between two qubit observables through their contrast (experiment E1 = Q5 of the paper).

Pair A = a.sigma, A' = a'.sigma at angle theta (a = Z axis, a' = (sin theta, 0, cos theta));
s = sin(theta/2), c = cos(theta/2), n2 = (a - a')/|a - a'| = (a - a')/(2s). Selecting the better of
the two needs only the sign of the contrast mu_A - mu_A' = Tr((A - A') Sigma), and A - A' = 2s n2.sigma.

Learners (one copy at a time, label y in {+-1}); each returns an unbiased estimate of mu_A - mu_A':
  ideal     non-physical: independent sharp outcomes o, o' of A and A' on every copy; y(o - o');
  grouped   A sharply on ceil(B/2) copies, A' on floor(B/2) copies; difference of the two means;
  joint     joint POVM of Proposition 4 at eta = 1/(c+s) (outcomes j, k); y(j - k)/eta;
  contrast  sharp measurement of n2.sigma (outcome o); 2 s y o.
Per-copy variance B Var(estimate) on maximally mixed data (Sigma = 0): 2, 4, 4s(c+s), 4s^2
(``per_copy_variance``).

Selection instance: y uniform, rho_y = (I + y r n2.sigma)/2. Then mu_A = r s = -mu_A', and the gap
g = mu_A - mu_A' = 2 r s, so r = g/(2s) (requires r <= 1). The learner selects A iff its estimate is
positive; a zero estimate is a fair coin flip.

Exact laws. Copies are i.i.d., so outcome counts are sufficient. Multiplying each outcome by the
label gives the law of the outcome on the state with Bloch vector r n2 (the label is folded in):
  ideal     y o ~ +-1 with mean rs, y o' with mean -rs, independent  ->  two binomials;
  grouped   two binomials with n_A + n_A' = B;
  joint     (yj, yk) has P(j', k') = [(1 + j'k'x) + eta r s (j' - k')]/4, x = eta(c - s): only
            (+,-) and (-,+) move the estimate, so (N_{+-}, N_{-+}, rest) is trinomial;
  contrast  y o ~ +-1 with mean r: one binomial.
``p_correct_exact`` sums these laws exactly (no Monte Carlo error); ``p_correct_mc`` samples the
same counts; ``p_correct_born`` samples copy by copy from the measurement operators (Born rule).
"""
from __future__ import annotations

import numpy as np
from scipy import stats

LEARNERS = ("ideal", "grouped", "joint", "contrast")
Z90 = float(stats.norm.ppf(0.9))


def _check_budget(B) -> int:
    if int(B) != B or B < 1:
        raise ValueError(f"budget must be a positive integer, got {B!r}")
    return int(B)


def _cs(theta_deg: float) -> tuple[float, float]:
    t = np.radians(theta_deg)
    return float(np.cos(t / 2)), float(np.sin(t / 2))


def pair_vectors(theta_deg: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(a, a', n2) as Bloch vectors; a = Z axis, a' = (sin theta, 0, cos theta)."""
    t = np.radians(theta_deg)
    a = np.array([0.0, 0.0, 1.0])
    ap = np.array([np.sin(t), 0.0, np.cos(t)])
    return a, ap, (a - ap) / np.linalg.norm(a - ap)


def instance_r(theta_deg: float, g: float) -> float:
    """Bloch length r = g/(2 sin(theta/2)) of the instance with gap g; ValueError if r > 1, if g < 0
    or if theta = 0 (no contrast direction)."""
    _, s = _cs(theta_deg)
    if g < 0:
        raise ValueError(f"gap must be >= 0, got {g}")
    if s <= 0:
        raise ValueError("theta must lie in (0, 180] degrees: at theta = 0 the observables coincide")
    r = g / (2 * s)
    if not 0 <= r <= 1:
        raise ValueError(f"gap g={g} not reachable at theta={theta_deg} (r={r:.3f})")
    return float(r)


def per_copy_variance(theta_deg: float, learner: str, g: float = 0.0) -> float:
    """Exact B * Var(estimate of mu_A - mu_A') per copy.

    g = 0: maximally mixed data (Sigma = 0): ideal 2, grouped 4, joint 4s(c+s), contrast 4s^2.
    g > 0: the selection instance with gap g; each value is reduced by the squared mean of its
    per-copy statistic (ideal 2 - g^2/2, grouped 4 - g^2, joint 4s(c+s) - g^2, contrast 4s^2 - g^2).
    For 'grouped' the value is exact for even B (copies split equally)."""
    if learner not in LEARNERS:
        raise ValueError(learner)
    if g > 0:
        instance_r(theta_deg, g)                          # the instance must exist (r <= 1)
    elif g < 0:
        raise ValueError(f"gap must be >= 0, got {g}")
    c, s = _cs(theta_deg)
    if learner == "ideal":
        return 2 - g ** 2 / 2
    if learner == "grouped":
        return 4 - g ** 2
    if learner == "joint":
        return 4 * s * (c + s) - g ** 2
    if learner == "contrast":
        return 4 * s ** 2 - g ** 2
    raise ValueError(learner)


def b90_normal(theta_deg: float, learner: str, g: float) -> float:
    """Normal approximation of B_0.9: z_0.9^2 V / g^2 with V the per-copy variance on the instance."""
    if not g > 0:
        raise ValueError("b90_normal needs a gap g > 0")
    return Z90 ** 2 * per_copy_variance(theta_deg, learner, g) / g ** 2


def joint_probs(theta_deg: float, r: float) -> np.ndarray:
    """Law of (yj, yk) under the joint POVM, order (+,+), (+,-), (-,+), (-,-); r = Bloch length along n2."""
    c, s = _cs(theta_deg)
    eta = 1 / (c + s)
    x = eta * (c - s)
    d = eta * r * s
    return np.array([(1 + x) / 4, ((1 - x) + 2 * d) / 4, ((1 - x) - 2 * d) / 4, (1 + x) / 4])


def _p_binom_above(n, p, thr):
    """P[X > thr] + P[X = thr]/2 for X ~ Bin(n, p) (vectorised over n, thr may be fractional)."""
    n = np.asarray(n)
    thr = np.asarray(thr, float)
    above = stats.binom.sf(np.floor(thr), n, p)
    tie = np.where(thr == np.floor(thr), stats.binom.pmf(thr.astype(np.int64), n, p), 0.0)
    return above + 0.5 * tie


def p_correct_exact(B: int, theta_deg: float, learner: str, g: float) -> float:
    """Exact Pr[select A] = Pr[estimate > 0] + Pr[estimate = 0]/2 on the instance with gap g."""
    B = _check_budget(B)
    r = instance_r(theta_deg, g)
    c, s = _cs(theta_deg)
    p = (1 + r * s) / 2                                   # P(y o = +1) for a sharp A reading
    if learner == "contrast":
        return float(_p_binom_above(B, (1 + r) / 2, B / 2))
    if learner == "ideal":
        # sum of y o (mean rs) and -y o' (mean rs): X + (B - Y) ~ Bin(2B, p)
        return float(_p_binom_above(2 * B, p, B))
    if learner == "grouped":
        nA, nB = (B + 1) // 2, B // 2
        if nB == 0:
            return float(_p_binom_above(nA, p, nA / 2))
        # estimate > 0  <=>  X nB > Y nA, with X ~ Bin(nA, p) the +1 count of y o and
        # Y ~ Bin(nB, 1 - p) the +1 count of y o' (integer arithmetic, exact ties)
        x = np.arange(nA + 1)
        num = x * nB
        ceil = -(-num // nA)                              # smallest integer >= x nB / nA
        below = stats.binom.cdf(ceil - 1, nB, 1 - p)      # P[Y < x nB / nA]
        tie = np.where(num % nA == 0, stats.binom.pmf(num // nA, nB, 1 - p), 0.0)
        return float(np.sum(stats.binom.pmf(x, nA, p) * (below + 0.5 * tie)))
    if learner == "joint":
        P = joint_probs(theta_deg, r)
        q = P[1] + P[2]
        M = np.arange(B + 1)
        w = stats.binom.pmf(M, B, q)
        keep = w > 1e-300
        inner = _p_binom_above(M[keep], P[1] / q, M[keep] / 2)
        return float(np.sum(w[keep] * inner))
    raise ValueError(learner)


def b90_exact(theta_deg: float, learner: str, g: float, lo: int = 1, hi: int = 1 << 22) -> int:
    """Smallest B with p_correct_exact(B) >= 0.9 (bisection on integers, then a local downward check)."""
    instance_r(theta_deg, g)                              # ValueError for impossible instances
    f = lambda B: p_correct_exact(B, theta_deg, learner, g)
    if f(lo) >= 0.9:
        return lo
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if f(mid) >= 0.9:
            hi = mid
        else:
            lo = mid
    # the success probability is monotone up to parity effects of ties; make sure no smaller B
    # within 4 steps also reaches 0.9
    for B in range(max(1, hi - 4), hi):
        if f(B) >= 0.9:
            return B
    return hi


def p_correct_mc(B: int, theta_deg: float, learner: str, g: float, rng: np.random.Generator,
                 T: int = 20000) -> float:
    """Monte Carlo Pr[select A] from T trials, drawing the outcome counts of the exact laws above."""
    B = _check_budget(B)
    r = instance_r(theta_deg, g)
    c, s = _cs(theta_deg)
    p = (1 + r * s) / 2
    if learner == "contrast":
        est = 2 * rng.binomial(B, (1 + r) / 2, T) - B
    elif learner == "ideal":
        est = (2 * rng.binomial(B, p, T) - B) - (2 * rng.binomial(B, 1 - p, T) - B)
    elif learner == "grouped":
        nA, nB = (B + 1) // 2, B // 2
        X = rng.binomial(nA, p, T)                        # +1 count of y o on the A copies
        Y = rng.binomial(nB, 1 - p, T)                    # +1 count of y o' on the A' copies
        est = (2 * X - nA) * nB - (2 * Y - nB) * nA if nB else 2 * X - nA   # sign of the estimate
    elif learner == "joint":
        N = rng.multinomial(B, joint_probs(theta_deg, r), size=T)
        est = N[:, 1] - N[:, 2]
    else:
        raise ValueError(learner)
    est = np.asarray(est)
    coin = rng.random(T) < 0.5
    return float(np.mean((est > 0) | ((est == 0) & coin)))


def _effects(theta_deg: float, learner: str) -> list[tuple[np.ndarray, list]]:
    """Measurement operators of each learner as a list of (effects, values) pairs, one per
    measurement setting; values[i] is the per-copy statistic attached to outcome i *before*
    multiplication by the label."""
    from jointpovm.axes import I2, dot_sigma
    from jointpovm.povm import analytic_pair_povm
    a, ap, n2 = pair_vectors(theta_deg)
    c, s = _cs(theta_deg)
    proj = lambda n: [(I2 + dot_sigma(n)) / 2, (I2 - dot_sigma(n)) / 2]
    if learner in ("ideal", "grouped"):
        return [(proj(a), [1.0, -1.0]), (proj(ap), [1.0, -1.0])]
    if learner == "joint":
        E = analytic_pair_povm(theta_deg)
        eta = 1 / (c + s)
        keys = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
        return [([E[k] for k in keys], [(j - k) / eta for j, k in keys])]
    if learner == "contrast":
        return [(proj(n2), [2 * s, -2 * s])]
    raise ValueError(learner)


def p_correct_born(B: int, theta_deg: float, learner: str, g: float, rng: np.random.Generator,
                   T: int = 4000) -> float:
    """Pr[select A] by copy-by-copy sampling: for every copy draw y, form rho_y, compute the outcome
    probabilities Tr(E rho_y) of the learner's measurement and draw the outcome. Validates the
    count-based laws used by ``p_correct_exact`` and ``p_correct_mc``."""
    from jointpovm.axes import I2, dot_sigma
    B = _check_budget(B)
    r = instance_r(theta_deg, g)
    _, _, n2 = pair_vectors(theta_deg)
    rho = {yv: (I2 + yv * r * dot_sigma(n2)) / 2 for yv in (1, -1)}
    settings = _effects(theta_deg, learner)
    y = np.where(rng.random((T, B)) < 0.5, 1, -1)

    def draw(effects, values):
        """Statistic values for every (trial, copy) drawn from the Born rule given y."""
        out = np.empty((T, B))
        u = rng.random((T, B))
        for yv in (1, -1):
            probs = np.array([np.real(np.trace(E @ rho[yv])) for E in effects])
            cum = np.cumsum(probs)
            idx = np.minimum(np.searchsorted(cum, u, side="right"), len(probs) - 1)
            sel = y == yv
            out[sel] = np.asarray(values)[idx[sel]]
        return out * y

    if learner == "ideal":
        za = draw(*settings[0])
        zb = draw(*settings[1])
        est = za.mean(1) - zb.mean(1)
    elif learner == "grouped":
        za = draw(*settings[0])[:, 0::2]                  # A on copies 0, 2, 4, ... (ceil(B/2) copies)
        zb = draw(*settings[1])[:, 1::2]                  # A' on copies 1, 3, ...
        nA, nB = za.shape[1], zb.shape[1]
        est = za.sum(1) * nB - zb.sum(1) * nA if nB else za.sum(1)
    else:
        est = draw(*settings[0]).sum(1)
    est = np.round(est, 9)
    coin = rng.random(T) < 0.5
    return float(np.mean((est > 0) | ((est == 0) & coin)))
