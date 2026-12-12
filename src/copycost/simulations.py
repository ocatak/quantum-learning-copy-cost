"""The fast exact simulations behind Section 6 of "The Copy Cost of Incompatibility".

Outcome counts are drawn from the exact outcome laws of the measurements (no state vectors), so that budgets up
to 10^6 copies and thousands of trials are cheap. Agreement of these laws with the Born rule on explicit operators
(and with Algorithms 2-4 of ``copycost.algorithms``) is checked in ``tests/``.

    6.1  anticommuting blocks   success_nonadaptive, success_seqhalving, bisect_b90, run_blocks
         block learner          p_beats_nulls, moss_winner_stats, success_blockselect, b90_cover_exact,
                                run_blocks_adaptive (Algorithm 6 against the cover learner)
    6.2  two qubit observables  per_copy_variance, p_correct_exact, p_correct_mc, b90_exact, run_pairs
    6.3  tilted family          success (contrast / grouped / joint), correct_mom (Algorithm 3), run_tilted

Every random part takes its generator explicitly. ``run_blocks`` uses one generator, seed 20261114, consumed in a
fixed order (curves, then B_0.9), and seeds 1000 + 17 r + G for the repeatability runs; ``run_pairs`` and
``run_tilted`` seed every item independently with ``default_rng([seed, ...item indices])``. A rerun gives
bit-identical results (``tests/test_reproduce.py``). ``run_blocks_adaptive`` seeds every stage-1 simulation with
``default_rng([seed, G, B1])``.
"""
from __future__ import annotations

import math
import time

import numpy as np
from scipy import stats

from .operators import kappa_cover_params

K_DEFAULT = 90
EPS_DEFAULT = 0.10
LEARNERS_PAIR = ("ideal", "grouped", "joint", "contrast")
LEARNERS_TILTED = ("contrast", "grouped", "joint")
T_DEFAULT = 0.3                      # signal t of the tilted hard instances
SEED_BLOCKS, SEED_PAIRS, SEED_TILTED = 20261114, 20261125, 20261126
SEED_BLOCKS_ADAPTIVE = 20261212


def _rng(*key) -> np.random.Generator:
    return np.random.default_rng([int(k) for k in key])


def bisect_b90(fun, G, lo: float = 10, hi: float = 2e6, rel: float = 1.02, iters: int = 26) -> float:
    """Budget at which fun(B, G) reaches 0.9: bisection in log B on a monotone (noisy) curve, stopped at relative
    resolution ``rel``. Returns the upper end of the bracket."""
    for _ in range(iters):
        mid = int(np.sqrt(lo * hi))
        if fun(mid, G) >= 0.9:
            hi = mid
        else:
            lo = mid
        if hi / lo < rel:
            break
    return hi


# ================================================================== 6.1 anticommuting blocks

def success_nonadaptive(B: int, G: int, learner: str, rng: np.random.Generator,
                        T: int = 4000, K: int = K_DEFAULT, eps: float = EPS_DEFAULT) -> float:
    """Pr[argmax empirical correlation = h] on the hard instances of H_{m,G} (K = mG, hidden index 0 by symmetry)
    for a non-adaptive learner with budget B. The statistic z = s b of candidate k is a +-1 variable with mean
    eps [k = h] (sharp) or eps [k = h]/sqrt(G) (joint POVM at sharpness 1/sqrt(G)), so counts are binomial.

    learner = 'grouped': round robin over G sharp contexts (Algorithm 2 with the contexts);
              'joint'  : the joint POVM (eq. (jointpovm)) of every block on every copy (Algorithm 2, groups = blocks);
              'oracle' : non-physical, all K sharp outcomes on every copy (the G = 1 baseline)."""
    if G < 1 or K % G:
        raise ValueError(f"G must divide K (got G={G}, K={K})")
    m = K // G
    if learner == "grouped":
        n = np.full(G, B // G)
        n[:B % G] += 1                                  # copies per context
        nk = np.repeat(n[None, :], m, axis=0).ravel()   # candidate (j, c) -> index j*G + c
        bias = eps
    elif learner == "joint":
        nk = np.full(K, B)
        bias = eps / np.sqrt(G)
    elif learner == "oracle":
        nk = np.full(K, B)
        bias = eps
    else:
        raise ValueError(learner)
    p = np.full(K, 0.5)
    p[0] = (1 + bias) / 2
    S = rng.binomial(np.broadcast_to(nk, (T, K)), np.broadcast_to(p, (T, K))) / np.maximum(nk, 1)
    S = S + 1e-9 * rng.random((T, K))                   # uniform tie-breaking
    return float(np.mean(S.argmax(1) == 0))


def success_seqhalving(B: int, G: int, rng: np.random.Generator,
                       T: int = 4000, K: int = K_DEFAULT, eps: float = EPS_DEFAULT) -> float:
    """Adaptive baseline: sequential halving over contexts. Each of ceil(log2 K) rounds spends B/R copies round robin
    on the contexts that still contain a surviving candidate, then keeps the better half (fresh data each round)."""
    ctx = np.tile(np.arange(G), K // G)                 # context of candidate k = j*G + c
    R = int(np.ceil(np.log2(K)))
    Br = B // R
    alive = np.ones((T, K), bool)
    p = np.full(K, 0.5)
    p[0] = (1 + eps) / 2
    for _ in range(R):
        need = np.zeros((T, G), bool)
        for c in range(G):
            need[:, c] = (alive & (ctx == c)).any(1)
        nc = need.sum(1)                                # contexts in use per trial
        base = Br // nc
        nk = np.where(alive, base[:, None], 0)
        S = rng.binomial(nk, np.broadcast_to(p, (T, K))) / np.maximum(nk, 1) + 1e-9 * rng.random((T, K))
        S[~alive] = -np.inf
        keep = int(np.ceil(alive[0].sum() / 2))
        idx = np.argsort(-S, 1)[:, :keep]
        alive = np.zeros((T, K), bool)
        np.put_along_axis(alive, idx, True, 1)
        if keep == 1:
            break
    return float(np.mean(alive[:, 0]))


def budget_grid() -> np.ndarray:
    """34 log-spaced budgets between 60 and 2.5e5 copies (Fig. 1)."""
    return np.unique(np.round(np.logspace(np.log10(60), np.log10(2.5e5), 34)).astype(int))


GS_CURVES = [2, 3, 5, 9]
GS_B90 = [1, 2, 3, 5, 6, 9, 10, 15, 18]


def b90_repeatability(learner: str, G_values=tuple(GS_B90), reps: int = 5, T: int = 6000,
                      K: int = K_DEFAULT, eps: float = EPS_DEFAULT) -> dict:
    """Five independent bisections of B_0.9 (seed 1000 + 17 r + G for run r and context number G), and the
    least-squares slope through the origin of B_0.9 against G for each run, with mean and standard deviation."""
    G_values = list(G_values)
    vals = np.zeros((reps, len(G_values)))
    for r in range(reps):
        for i, G in enumerate(G_values):
            rng = np.random.default_rng(1000 + 17 * r + G)
            vals[r, i] = bisect_b90(lambda B, G_: success_nonadaptive(B, G_, learner, rng, T=T, K=K, eps=eps), G)
    g = np.array(G_values, float)
    slopes = [(g @ v) / (g @ g) for v in vals]
    return {"b90": vals.tolist(), "slope_mean": float(np.mean(slopes)), "slope_sd": float(np.std(slopes, ddof=1))}


def run_blocks(seed: int = SEED_BLOCKS, T: int = 4000, T_b90: int = 6000, progress: bool = False) -> dict:
    """Section 6.1, Fig. 1: success curves (G = 2, 3, 5, 9 and the ideal learner), B_0.9 for nine values of G with
    the cover learner on G contexts ('grouped'), on joint POVMs ('joint') and sequential halving, and the
    repeatability of B_0.9 over five seeds."""
    rng = np.random.default_rng(seed)
    K, eps = K_DEFAULT, EPS_DEFAULT
    Bgrid = budget_grid()
    res = {"eps": eps, "K": K, "T": T, "B": Bgrid.tolist(), "curves": {}}
    for G in GS_CURVES:
        for L in ["grouped", "joint"]:
            res["curves"][f"{L}_G{G}"] = [success_nonadaptive(int(B), G, L, rng, T) for B in Bgrid]
        res["curves"][f"seqhalving_G{G}"] = [success_seqhalving(int(B), G, rng, T) for B in Bgrid]
        if progress:
            print(f"blocks: curves G={G} done", flush=True)
    res["curves"]["oracle"] = [success_nonadaptive(int(B), 1, "oracle", rng, T) for B in Bgrid]
    b90 = {"G": GS_B90, "grouped": [], "joint": [], "seqhalving": []}
    for G in GS_B90:
        b90["grouped"].append(bisect_b90(lambda B, G: success_nonadaptive(B, G, "grouped", rng, T_b90), G))
        b90["joint"].append(bisect_b90(lambda B, G: success_nonadaptive(B, G, "joint", rng, T_b90), G))
        b90["seqhalving"].append(bisect_b90(lambda B, G: success_seqhalving(B, G, rng, T_b90), G))
        if progress:
            print(f"blocks: B_0.9 G={G:2d}: grouped {b90['grouped'][-1]}  joint {b90['joint'][-1]}  "
                  f"seq. halving {b90['seqhalving'][-1]}", flush=True)
    res["b90"] = b90
    res["repeats"] = {"reps": 5, "T": 6000, "G": GS_B90,
                      "grouped": b90_repeatability("grouped"), "joint": b90_repeatability("joint")}
    return res


# ------------------------------------------------------------------ 6.1, adaptive: the block learner (Algorithm 6)
# Hard instances of H_{m,G} with hidden candidate h = (block 0, arm 0). In every block the statistic y b of a
# candidate is a +-1 variable with mean eps for the hidden candidate and 0 for every other one, and the outcomes
# of different blocks are independent. Algorithm 6 succeeds if the winner of block 0 is the hidden candidate
# (stage 1, a G-armed bandit; the other blocks do not matter, since all their candidates have mean 0) and this
# winner then has the largest count among the m winners (stage 2, B2 fresh copies). The two stages use different
# copies, so the success probability is the product of the two probabilities; the second one is computed exactly.

def p_beats_nulls(n: int, eps: float, n_null: int) -> float:
    """Exact probability that a count X ~ Bin(n, (1+eps)/2) is selected as the largest among itself and ``n_null``
    independent Bin(n, 1/2) counts, ties broken uniformly at random. With p and F the pmf and cdf of Bin(n, 1/2)
    and M = n_null + 1, this is sum_x P[X = x] (F(x)^M - F(x-1)^M) / (M p(x))."""
    if n < 0 or n_null < 0:
        raise ValueError("n and n_null must be non-negative")
    if n_null == 0:
        return 1.0
    M = n_null + 1
    sd = math.sqrt(n) / 2
    lo = max(0, int(n / 2 - 40 * sd - 2))
    hi = min(n, int(n * (1 + eps) / 2 + 40 * sd + 2))
    x = np.arange(lo, hi + 1)
    px = stats.binom.pmf(x, n, (1 + eps) / 2)
    p0 = stats.binom.pmf(x, n, 0.5)
    F = stats.binom.cdf(x, n, 0.5)
    with np.errstate(divide="ignore", invalid="ignore"):
        u = np.where(F > 0, p0 / F, 1.0)                              # P[null = x | null <= x]
        # (F^M - (F - p0)^M) / (M p0) = F^(M-1) (1 - (1-u)^M) / (M u), computed without cancellation
        ratio = np.where(u > 1e-300, -np.expm1(M * np.log1p(-np.minimum(u, 1.0))) / (M * np.maximum(u, 1e-300)), 1.0)
        term = np.where(F > 0, np.exp((M - 1) * np.log(np.maximum(F, 1e-300))) * ratio, 0.0)
    return float(np.clip(np.sum(px * term), 0.0, 1.0))


def moss_winner_stats(B1: int, G: int, rng: np.random.Generator, T: int = 2000, eps: float = EPS_DEFAULT) -> dict:
    """Stage 1 of Algorithm 6 in the block of the hidden candidate: T independent runs of MOSS with G arms and
    horizon B1; arm 0 has reward mean (1+eps)/2 and the other arms 1/2. Returns the probability that the block
    winner is arm 0 under three rules for choosing the winner:

    'last_half'    a play drawn uniformly from the last ceil(B1/2) rounds, as in Algorithm 6 (the mean fraction of
                   plays of arm 0 in these rounds). The regret of these rounds is at most the total regret, which
                   gives the constant 139 of Proposition 4(iii);
    'uniform'      a play drawn uniformly from all B1 rounds (Proposition 4(iii) then holds with the constant 70);
    'most_played'  the arm played most often. This rule is not covered by Proposition 4(iii)."""
    if B1 < 1 or G < 1:
        raise ValueError("need B1 >= 1 and G >= 1")
    if G == 1:
        return {"uniform": 1.0, "last_half": 1.0, "most_played": 1.0}
    p = np.full(G, 0.5)
    p[0] = (1 + eps) / 2
    N = np.zeros((T, G))
    S = np.zeros((T, G))
    rows = np.arange(T)
    L = -(-B1 // 2)                                                   # length of the last half
    N0_before = np.zeros(T)
    for t in range(B1):
        if t == B1 - L:
            N0_before = N[:, 0].copy()                                # plays of arm 0 before the last half
        if t < G:                                                     # every arm once (arms 1..B1 only if B1 < G)
            I = np.full(T, t)
        else:                                                         # MOSS index, ties broken at random
            index = S / N + np.sqrt(np.maximum(np.log(B1 / (G * N)), 0) / N) + 1e-12 * rng.random((T, G))
            I = index.argmax(1)
        r = rng.random(T) < p[I]
        N[rows, I] += 1
        S[rows, I] += r
    most = (N + 1e-9 * rng.random((T, G))).argmax(1)
    return {"uniform": float(np.mean(N[:, 0]) / B1), "last_half": float(np.mean(N[:, 0] - N0_before) / L),
            "most_played": float(np.mean(most == 0))}


def success_blockselect(B: int, G: int, rng: np.random.Generator, T: int = 2000, K: int = K_DEFAULT,
                        eps: float = EPS_DEFAULT, recommend: str = "last_half") -> float:
    """Pr[k_hat = h] of the block learner (Algorithm 6) with budget B on the hard instances of H_{m,G}, K = mG.
    Stage 1 is simulated (``moss_winner_stats``), stage 2 is exact (``p_beats_nulls``).
    recommend = 'last_half' is Algorithm 6 as stated; 'uniform' and 'most_played' are the variants described in
    ``moss_winner_stats``."""
    if G < 1 or K % G:
        raise ValueError(f"G must divide K (got G={G}, K={K})")
    if B < 2:
        raise ValueError("Algorithm 6 needs B >= 2")
    if recommend not in RULES_BLOCK:
        raise ValueError(recommend)
    B1, B2 = -(-B // 2), B // 2
    return moss_winner_stats(B1, G, rng, T, eps)[recommend] * p_beats_nulls(B2, eps, K // G - 1)


def b90_cover_exact(G: int, K: int = K_DEFAULT, eps: float = EPS_DEFAULT) -> int:
    """Exact B_0.9 of the cover learner on G sharp contexts with the same number n of copies per context: G times
    the smallest n at which the hidden candidate beats the K - 1 others with probability at least 0.9."""
    f = lambda n: p_beats_nulls(n, eps, K - 1)
    lo, hi = 1, 2
    while f(hi) < 0.9:
        lo, hi = hi, 2 * hi
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if f(mid) >= 0.9 else (mid, hi)
    while hi > 1 and f(hi - 1) >= 0.9:                                # the curve is not exactly monotone in n (ties)
        hi -= 1
    return G * hi


RULES_BLOCK = ("uniform", "last_half", "most_played")
GS_ADAPTIVE = [2, 3, 5, 9]                    # fixed K = 90, as in Fig. 1
G_FIXED, MS_ADAPTIVE = 3, [30, 300, 3000, 30000, 300000, 3000000]


def run_blocks_adaptive(seed: int = SEED_BLOCKS_ADAPTIVE, T: int = 2000, rel: float = 1.03,
                        progress: bool = False) -> dict:
    """Section 6.1, adaptive learners: B_0.9 on the hard instances of H_{m,G} for the cover learner on G contexts
    (exact), the block learner as stated in Algorithm 6 ('block_last_half') and its two variants ('block_uniform',
    'block_most_played'); (a) K = 90 and G = 2, 3, 5, 9, (b) G = 3 and m from 30 to 3 x 10^6. The stage-1 simulation
    for (G, B1) is seeded with [seed, G, B1] and shared by the three rules and by all m."""
    eps = EPS_DEFAULT
    cache: dict[tuple, dict] = {}

    def stage1(B1: int, G: int) -> dict:
        if (G, B1) not in cache:
            cache[(G, B1)] = moss_winner_stats(B1, G, _rng(seed, G, B1), T, eps)
        return cache[(G, B1)]

    def b90_block(G: int, m: int, rule: str) -> int:
        fun = lambda B, G_: stage1(-(-B // 2), G_)[rule] * p_beats_nulls(B // 2, eps, m - 1)
        return int(bisect_b90(fun, G, lo=10, hi=4e6, rel=rel))

    res = {"eps": eps, "T": T, "rel": rel, "seed": seed}
    a = {"K": K_DEFAULT, "G": GS_ADAPTIVE, "cover": [], **{f"block_{r}": [] for r in RULES_BLOCK}}
    for G in GS_ADAPTIVE:
        m = K_DEFAULT // G
        a["cover"].append(b90_cover_exact(G, K_DEFAULT, eps))
        for r in RULES_BLOCK:
            a[f"block_{r}"].append(b90_block(G, m, r))
        if progress:
            print(f"blocks_adaptive: K=90 G={G}: cover {a['cover'][-1]}  " +
                  "  ".join(f"{r} {a['block_' + r][-1]}" for r in RULES_BLOCK), flush=True)
    res["fixed_K"] = a
    b = {"G": G_FIXED, "m": MS_ADAPTIVE, "K": [G_FIXED * m for m in MS_ADAPTIVE], "cover": [],
         **{f"block_{r}": [] for r in RULES_BLOCK}}
    for m in MS_ADAPTIVE:
        b["cover"].append(b90_cover_exact(G_FIXED, G_FIXED * m, eps))
        for r in RULES_BLOCK:
            b[f"block_{r}"].append(b90_block(G_FIXED, m, r))
        if progress:
            print(f"blocks_adaptive: G={G_FIXED} m={m}: cover {b['cover'][-1]}  " +
                  "  ".join(f"{r} {b['block_' + r][-1]}" for r in RULES_BLOCK), flush=True)
    res["fixed_G"] = b
    return res


# ================================================================== 6.2 two qubit observables
# Pair A = a.sigma, A' = a'.sigma at angle theta; s = sin(theta/2), c = cos(theta/2); instance
# rho_y = (I + y r n2.sigma)/2 with y uniform, gap g = mu_A - mu_A' = 2 r s. Learners (each an unbiased estimate of
# mu_A - mu_A' from one copy at a time; select A iff positive, a zero estimate is a fair coin):
#   ideal     independent sharp outcomes o, o' of A, A' on every copy: y(o - o')            (not physical)
#   grouped   A sharply on ceil(B/2) copies, A' on floor(B/2) copies (Algorithm 2 with the contexts)
#   joint     the joint POVM of Proposition 3 at eta = 1/(c+s), outcomes (j, k): y(j - k)/eta
#   contrast  sharp measurement of n2.sigma (Algorithm 4): 2 s y o
# Exact laws (counts are sufficient; the label is folded into the outcome):
#   ideal:    y o ~ +-1 with mean r s and y o' with mean -r s, independent;   contrast: y o with mean r;
#   joint:    P(j', k') = [(1 + j'k'x) + eta r s (j' - k')]/4, x = eta (c - s): trinomial (N+-, N-+, rest).

def _cs(theta_deg: float) -> tuple[float, float]:
    t = np.radians(theta_deg)
    return float(np.cos(t / 2)), float(np.sin(t / 2))


def _check_budget(B) -> int:
    if int(B) != B or B < 1:
        raise ValueError(f"budget must be a positive integer, got {B!r}")
    return int(B)


def instance_r(theta_deg: float, g: float) -> float:
    """Bloch length r = g/(2 sin(theta/2)) of the instance with gap g; ValueError if r > 1, g < 0 or theta = 0."""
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
    """B Var(estimate of mu_A - mu_A') per copy. g = 0 is maximally mixed data: ideal 2, grouped 4, joint 4s(c+s),
    contrast 4s^2. g > 0: the same, reduced by the squared mean g^2 of the per-copy statistic (ideal 2 - g^2/2,
    grouped 4 - g^2, joint 4s(c+s) - g^2, contrast 4s^2 - g^2; grouped is exact for even B)."""
    if learner not in LEARNERS_PAIR:
        raise ValueError(learner)
    if g > 0:
        instance_r(theta_deg, g)
    elif g < 0:
        raise ValueError(f"gap must be >= 0, got {g}")
    c, s = _cs(theta_deg)
    if learner == "ideal":
        return 2 - g ** 2 / 2
    if learner == "grouped":
        return 4 - g ** 2
    if learner == "joint":
        return 4 * s * (c + s) - g ** 2
    return 4 * s ** 2 - g ** 2


def joint_probs(theta_deg: float, r: float) -> np.ndarray:
    """Law of (yj, yk) under the joint POVM, order (+,+), (+,-), (-,+), (-,-); r = Bloch length along n2."""
    c, s = _cs(theta_deg)
    eta = 1 / (c + s)
    x = eta * (c - s)
    d = eta * r * s
    return np.array([(1 + x) / 4, ((1 - x) + 2 * d) / 4, ((1 - x) - 2 * d) / 4, (1 + x) / 4])


def _p_binom_above(n, p, thr):
    """P[X > thr] + P[X = thr]/2 for X ~ Bin(n, p) (vectorised over n; thr may be fractional)."""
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
        # estimate > 0  <=>  X nB > Y nA, X ~ Bin(nA, p) the +1 count of y o, Y ~ Bin(nB, 1 - p) that of y o'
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
    """Smallest B with p_correct_exact(B) >= 0.9 (integer bisection, then a local downward check for parity effects)."""
    instance_r(theta_deg, g)
    f = lambda B: p_correct_exact(B, theta_deg, learner, g)
    if f(lo) >= 0.9:
        return lo
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if f(mid) >= 0.9:
            hi = mid
        else:
            lo = mid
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


def instance_variance_ratios(theta_deg: float, g: float, common: float) -> dict:
    """Per-copy variances relative to the ideal learner on an instance with the gap g and a common component
    ``common`` along the bisector n1 (mu_A = common + g/2, mu_A' = common - g/2): the Bloch vector is
    (g/(2s)) n2 + (common/c) n1. The ideal learner has variance (1 - mu_A^2) + (1 - mu_A'^2), grouping twice that;
    the joint (4s(c+s) - g^2) and contrast (4s^2 - g^2) variances do not depend on the state."""
    c, s = _cs(theta_deg)
    mu_A, mu_Ap = common + g / 2, common - g / 2
    r = np.hypot(g / (2 * s), common / c)             # n1 and n2 are orthogonal
    if r > 1:
        raise ValueError("instance does not exist (|r| > 1)")
    V = {"ideal": (1 - mu_A ** 2) + (1 - mu_Ap ** 2), "grouped": 2 * (1 - mu_A ** 2) + 2 * (1 - mu_Ap ** 2),
         "joint": 4 * s * (c + s) - g ** 2, "contrast": 4 * s ** 2 - g ** 2}
    return {"theta_deg": theta_deg, "gap_g": g, "mu_A": mu_A, "mu_Ap": mu_Ap, "r": float(r),
            "ratio_to_ideal": {k: v / V["ideal"] for k, v in V.items() if k != "ideal"},
            "joint_over_contrast": (c + s) / s}


E1_THETAS = [5, 10, 20, 30, 45, 60, 90]


def run_pairs(thetas=E1_THETAS, g: float = 0.02, T_mc: int = 20000, curve_theta: float = 20.0,
              T_curve: int = 20000, progress: bool = False) -> dict:
    """Section 6.2, Fig. 2: exact and Monte Carlo B_0.9 of the four learners at seven angles, ratios to the ideal
    learner, success curves at 20 degrees (exact and Monte Carlo), and the instance with a common component."""
    L = list(LEARNERS_PAIR)
    res = {"gap_g": g, "thetas_deg": list(thetas), "learners": L, "seed": SEED_PAIRS, "T_mc": T_mc,
           "seed_convention": "default_rng([seed, theta_index, learner_index, part]); part 0 = MC B_0.9, 2 = curve",
           "variance_mixed": {l: [per_copy_variance(th, l) for th in thetas] for l in L},
           "b90_exact": {l: [] for l in L}, "b90_mc": {l: [] for l in L}}
    for i, th in enumerate(thetas):
        for j, l in enumerate(L):
            res["b90_exact"][l].append(b90_exact(th, l, g))
            rng = _rng(SEED_PAIRS, i, j, 0)
            res["b90_mc"][l].append(int(bisect_b90(lambda B, _: p_correct_mc(B, th, l, g, rng, T_mc), 0,
                                                   lo=2, hi=1e6, rel=1.01)))
        if progress:
            print(f"pairs: theta={th:3d}: " + "  ".join(f"{l} {res['b90_exact'][l][-1]}" for l in L), flush=True)
    res["ratio_to_ideal_exact"] = {l: [b / bi for b, bi in zip(res["b90_exact"][l], res["b90_exact"]["ideal"])]
                                   for l in L}
    ic = thetas.index(curve_theta) if curve_theta in thetas else 0
    Bc = np.unique(np.round(np.logspace(np.log10(4), np.log10(6e4), 40)).astype(int)).tolist()
    curve = {"theta_deg": curve_theta, "B": Bc, "T": T_curve, "exact": {}, "mc": {}}
    for j, l in enumerate(L):
        curve["exact"][l] = [p_correct_exact(B, curve_theta, l, g) for B in Bc]
        rng = _rng(SEED_PAIRS, ic, j, 2)
        curve["mc"][l] = [p_correct_mc(B, curve_theta, l, g, rng, T_curve) for B in Bc]
    res["curve"] = curve
    res["common_component"] = instance_variance_ratios(20.0, g, 0.8)
    return res


# ================================================================== 6.3 tilted family
# Hard instance D_J (J = candidate 0 by symmetry): label y = 1, rho_J = (I + t P_J)/2^N, mu_k = t sin(eps) [k = J].
# Learners (budget B, one copy at a time; the argmax of the estimates is selected):
#   contrast  each copy measures a uniformly random P_k sharply; plug-in estimate of Tr(P_k rho) from the copies that
#             measured P_k (0 if none)
#   grouped   each A_k sharply on B/K copies (G = K contexts; the B mod K extra copies go to random candidates)
#   joint     the kappa-cover measurement: Z_0 with probability p (outcome reported for every k), else the joint POVM
#             of P_1..P_K; eta = 1/(cos eps + sqrt(K) sin eps), p = eta cos eps; statistic y b_k/eta
# Exact count laws: contrast (k, o) multinomial in k, binomial in o given the counts; grouped independent binomials;
# joint: Bin(B, 1 - p) P-copies, K independent coordinate sums (mean t/sqrt(K) for k = J), common Z_0 coin sum.

def _argmax_is_zero(S: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    S = S + 1e-9 * rng.random(S.shape)                    # uniform tie-breaking
    return S.argmax(1) == 0


def _check_K(K: int) -> int:
    if int(K) != K or K < 2:
        raise ValueError(f"the tilted family needs an integer K >= 2, got {K!r}")
    return int(K)


def correct(B: int, K: int, learner: str, rng: np.random.Generator, T: int = 4000,
            t: float = T_DEFAULT, eps: float | None = None) -> np.ndarray:
    """Boolean array (T,): did trial i select J?"""
    K = _check_K(K)
    if int(B) != B or B < 1:
        raise ValueError(f"budget must be a positive integer, got {B!r}")
    if not 0 <= t <= 1:
        raise ValueError(f"t must lie in [0, 1] (rho_J must be a state), got {t}")
    eps = 1.0 / K if eps is None else eps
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


def success(B: int, K: int, learner: str, rng: np.random.Generator, T: int = 4000,
            t: float = T_DEFAULT, eps: float | None = None) -> float:
    """Pr[selected = J] on the hard instance J (= candidate 0), T Monte Carlo trials."""
    return float(np.mean(correct(B, K, learner, rng, T, t, eps)))


def mom_blocks(K: int, delta: float) -> int:
    """Number of blocks n_b = ceil(8 log(K^2/delta)) of Algorithm 3."""
    return int(math.ceil(8 * math.log(K ** 2 / delta)))


def correct_mom(B: int, K: int, rng: np.random.Generator, T: int = 4000, t: float = T_DEFAULT,
                eps: float | None = None, delta: float = 0.1, chunk: int = 250) -> np.ndarray:
    """Algorithm 3 (median-of-means contrast learner) with the random-P_k scheme of Theorem 4(ii); boolean array (T,):
    did trial i select J (= candidate 0)? The B copies are split into n_b blocks of n = floor(B/n_b) copies (the
    remaining copies are not used); per block the counts over the 2K cells (k, s) are multinomial with probabilities
    (1 + t s [k = J])/(2K); Zbar_ij = (sin(eps)/2) K (S_i - S_j)/n with S_k the sum of the outcomes s of the copies
    that measured P_k; gamma_ij is the median over blocks; the learner returns argmax_i min_j gamma_ij.
    Requires B >= 2 n_b."""
    K = _check_K(K)
    eps = 1.0 / K if eps is None else eps
    m = mom_blocks(K, delta)
    if B < 2 * m:
        raise ValueError(f"Algorithm 3 needs B >= 2 n_b = {2 * m} (got B={B})")
    n = B // m
    p = np.full((K, 2), 0.5 / K)
    p[0] = [(1 + t) / (2 * K), (1 - t) / (2 * K)]
    out = np.empty(T, bool)
    for a in range(0, T, chunk):
        Tc = min(chunk, T - a)
        N = rng.multinomial(n, p.ravel(), size=(Tc, m)).reshape(Tc, m, K, 2)
        S = (N[..., 0] - N[..., 1]).astype(float)                 # (Tc, m, K): sum of s per candidate
        Zb = (S[..., :, None] - S[..., None, :]) * (K * np.sin(eps) / (2 * n))   # block means of f_ij
        gam = np.median(Zb, axis=1)                                 # (Tc, K, K), antisymmetric, zero diagonal
        score = gam.min(-1)                                         # min_j gamma_ij (j = i gives 0)
        out[a:a + Tc] = _argmax_is_zero(score, rng)
    return out


def success_mom(B: int, K: int, rng: np.random.Generator, T: int = 4000, t: float = T_DEFAULT,
                eps: float | None = None, delta: float = 0.1) -> float:
    return float(np.mean(correct_mom(B, K, rng, T, t, eps, delta)))


def adaptive_lower_bound(B, K: int):
    """Theorem 4(iii): worst-case expected excess risk >= (sin(eps)/16) sqrt(K/B) for K >= 4 and B >= K/4;
    returns sqrt(K/B)/16 (the bound divided by sin(eps))."""
    K = _check_K(K)
    Bs = np.asarray(B, float)
    if K < 4 or not np.all(Bs >= K / 4):
        raise ValueError("Theorem 4(iii) needs K >= 4 and B >= K/4")
    return np.sqrt(K / Bs) / 16


E2_KS = [4, 6, 8, 10, 12, 16, 20]


def run_tilted(Ks=E2_KS, t: float = T_DEFAULT, reps: int = 5, T_b90: int = 20000, K_worst: int = 8,
               T_worst: int = 4000, delta: float = 0.1, T_mom: int = 4000, mom_reps: int = 3,
               progress: bool = False) -> dict:
    """Section 6.3, Fig. 3: B_0.9 of the contrast, grouped and joint learners for K = 4..20 (five seeds), their
    scalings, the worst-case expected excess risk of the three learners over the signal t at K = 8, and B_0.9 of
    Algorithm 3 on the same measurement (three seeds)."""
    L = list(LEARNERS_TILTED)
    res = {"t": t, "eps": "1/K", "Ks": list(Ks), "learners": L, "seed": SEED_TILTED, "T_b90": T_b90, "reps": reps,
           "b90_resolution": 0.01,
           "seed_convention": "default_rng([seed, K, learner_index, part, rep/index]); part 0 = B_0.9 rep, "
                              "3 = worst-case excess; Algorithm 3: [seed, K, 9, 0, rep]",
           "eta_kappa_cover": [kappa_cover_params(K)[0] for K in Ks],
           "p_z0": [kappa_cover_params(K)[1] for K in Ks],
           "b90_reps": {l: [] for l in L}, "b90_mean": {l: [] for l in L}}
    t0 = time.time()
    for K in Ks:
        for j, l in enumerate(L):
            vals = []
            for r in range(reps):
                rng = _rng(SEED_TILTED, K, j, 0, r)
                vals.append(int(bisect_b90(lambda B, _: success(B, K, l, rng, T=T_b90, t=t), 0, lo=10, hi=1e8,
                                           rel=1.01)))
            res["b90_reps"][l].append(vals)
            res["b90_mean"][l].append(float(np.mean(vals)))
        if progress:
            print(f"tilted: K={K:2d}: " + "  ".join(f"{l} {res['b90_mean'][l][-1]:.0f}" for l in L)
                  + f"  ({time.time() - t0:.0f} s)", flush=True)
    Ka = np.array(Ks, float)
    eps = 1 / Ka
    res["norm_contrast_KlogK"] = {l: (np.array(res["b90_mean"][l]) * t ** 2 / (Ka * np.log(Ka))).tolist() for l in L}
    res["norm_grouped_K3logK"] = (np.array(res["b90_mean"]["grouped"]) * (t * np.sin(eps)) ** 2
                                  / (Ka * np.log(Ka))).tolist()
    res["loglog_slope"] = {l: float(np.polyfit(np.log(Ka), np.log(np.array(res["b90_mean"][l]) / np.log(Ka)), 1)[0])
                           for l in L}
    res["ratio_joint_over_contrast"] = (np.array(res["b90_mean"]["joint"])
                                        / np.array(res["b90_mean"]["contrast"])).tolist()
    res["ratio_grouped_over_contrast"] = (np.array(res["b90_mean"]["grouped"])
                                          / np.array(res["b90_mean"]["contrast"])).tolist()
    # worst-case expected excess risk over t (instances J, y = 1, rho_J = (I + t P_J)/2^N), K = K_worst
    K = K_worst
    tg = np.logspace(-2.5, 0, 26)
    Bg = [int(b) for b in np.unique(np.round(np.logspace(np.log10(K), 6.5, 15)))]
    wc = {"K": K, "t_grid": tg.tolist(), "B": Bg, "T": T_worst, "excess_over_sin_eps": {}}
    for j, l in enumerate(L):
        vals = []
        for b_i, B in enumerate(Bg):
            rng = _rng(SEED_TILTED, K, j, 3, b_i)
            ex = [(1 - success(B, K, l, rng, T=T_worst, t=tt)) * tt / 2 for tt in tg]   # / sin(eps)
            vals.append(float(max(ex)))
        wc["excess_over_sin_eps"][l] = vals
    wc["lower_bound_expected_over_sin_eps"] = [float(np.sqrt(K / B) / 16) if B >= K / 4 else None for B in Bg]
    res["worst_case_excess"] = wc
    # Algorithm 3 (median-of-means contrast learner) with the random-P_k scheme
    mom = {"delta": delta, "T": T_mom, "reps": mom_reps, "seed_convention": "default_rng([seed, K, 9, 0, rep])",
           "b90_reps": [], "b90_mean": []}
    for K in Ks:
        vals = []
        m = mom_blocks(K, delta)
        for r in range(mom_reps):
            rng = _rng(SEED_TILTED, K, 9, 0, r)
            vals.append(int(bisect_b90(lambda B, _: success_mom(B, K, rng, T=T_mom, t=t, delta=delta), 0,
                                       lo=2 * m, hi=1e8, rel=1.01)))
        mom["b90_reps"].append(vals)
        mom["b90_mean"].append(float(np.mean(vals)))
        if progress:
            print(f"tilted: Algorithm 3 K={K:2d}: B_0.9 {mom['b90_mean'][-1]:.0f}  "
                  f"({time.time() - t0:.0f} s)", flush=True)
    mom["ratio_to_plugin_contrast"] = (np.array(mom["b90_mean"]) / np.array(res["b90_mean"]["contrast"])).tolist()
    # budget at which the bound of Lemma 3 / Theorem 4(ii) guarantees success probability >= 1 - delta:
    # B > (34/t)^2 K log(K/delta)
    mom["theorem_budget_for_1_minus_delta"] = ((34 / t) ** 2 * Ka * np.log(Ka / delta)).tolist()
    res["algorithm3"] = mom
    return res
